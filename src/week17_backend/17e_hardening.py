"""
17e 工程化: API Key、越权、限流(请求数 + token)、CORS、请求体大小、访问日志和 trace

基于 17a-17d 的服务(service/), 第 14 周的 OpenTelemetry(FastAPI 0.168 自带埋点, 这里用内存导出器检查 span),
第 15 周 15c 攻击测试表的写法。服务代码: service/security.py(KeyStore / RateLimiter / UsageStore / StreamTokens / Security),
api.py 的鉴权依赖、归属检查、访问日志, main.py 的组装(默认开启鉴权)。

为什么做:
到 17d 为止服务谁都能调。它会花模型额度、能读仓库源码、还能发评论(需要审批的副作用), 而且有多个用户:
没有鉴权就不能放到 127.0.0.1 以外; 只有鉴权、没有"这个任务是不是你的"检查, 用户 A 换个 id 就能看用户 B 的分析结果。

需要掌握的:
1. API Key 怎么存: 只存哈希, 明文只在签发时给一次; 比较用 hmac.compare_digest。key 是 32 字节随机数, SHA-256 就够,
   bcrypt / argon2 这类慢哈希是给"人记得住的密码"用的(防暴力猜测)
2. 认证(authentication: 你是谁) vs 授权(authorization: 你能做什么): 401 vs 403; 普通用户不能导入本机目录(读服务端磁盘)是授权
3. BOLA(Broken Object Level Authorization, 对象级越权, OWASP API 安全第一名): 每个按 id 取对象的接口都要查"是不是你的";
   别人的对象返回 404 而不是 403, 否则攻击者能确认这个 id 存在
4. AI 服务的限流有两层: 请求频率(令牌桶 token bucket: 桶里最多 N 个令牌, 每秒补 r 个, 一个请求拿一个) 和 模型用量
   (每天的 token 上限 + 同时运行的任务数); 返回 429 + Retry-After, 不同原因用不同的 problem type
5. CORS 不是鉴权: 它只让浏览器拒绝把响应交给别的网站的脚本; curl、脚本照样能调。只放行自己的前端域名;
   用 Bearer token 而不是 cookie 时不需要 allow_credentials
6. 浏览器的 EventSource 不能带请求头: 用 key 换一个只对一个任务有效、60 秒过期的 stream token(HMAC 签名, 服务端不用存)
7. 可观测: 每个请求一行 JSON 访问日志(request_id、路由模板、状态码、耗时、key_id、trace_id), 不记 Authorization 和原始路径里的 id;
   trace 里带 request.id, 日志和 trace 能互相找到

不需要关心的:
- OAuth 2.1 / OIDC 登录、用户注册(产品是单团队内部工具, API Key 够用; 远程 MCP 用 OAuth 的情况在 17g 提一下)
- HTTPS(部署时由反向代理做; 本服务只监听 127.0.0.1)
- 多实例下的限流(令牌桶和用量要放到 Redis), WAF

练习(都已实现, 读代码 + 看结果):
- Part A 攻击测试表(假模型): 没带 key / 格式错 / secret 错 / 已吊销; 用户 B 读、订阅、取消、批准、WebSocket 连接用户 A 的任务;
  普通用户导入本机目录; 1 MB 请求体; stream token 伪造 / 过期 / 用在别的任务; 数据库里能不能找到 key 明文
- Part B 限流: 连发 30 个请求(桶 20); 当天 token 用完后再提交; 同时运行 2 个任务时提交第 3 个; 真实模型一次任务后用量记账是否和事件里的 token 一致
- Part C CORS: 允许的源和不允许的源各发一次预检(OPTIONS)和普通请求, 看响应头
- Part D 日志和 trace: 访问日志的字段, 有没有泄露 key; FastAPI 自带埋点产生了哪些 span, 属性里有没有 key, 日志的 trace_id 能否对上 span
- 运行: python 17e_hardening.py attacks | limits | cors | observe | all

提示:
- 测试都在进程内(TestClient), 每个 Part 用一个新的临时数据目录; 只有 Part B 的记账检查起真实服务(SCNet-Max)
- 结果: devenv_temp/test_results/week17/17e_results.json; 结论写在 week17 notes §5
"""

import importlib
import json
import logging
import secrets
import shutil
import sys
import tempfile
import time
from pathlib import Path

from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from framework.free_models import ensure_quota
from framework.harness import TaskStore
from framework.providers import split
from week17_backend.service.actions import CommentStore
from week17_backend.service.api import create_app
from week17_backend.service.core import ProductService
from week17_backend.service.repos import RepoService, RepoStore
from week17_backend.service.security import (
    KeyStore,
    RateLimiter,
    Security,
    StreamTokens,
    UsageStore,
)
from week17_backend.service.tasks import TaskService

w17c = importlib.import_module("week17_backend.17c_tasks_sse")
w17d = importlib.import_module("week17_backend.17d_websocket")

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week17"
RESULTS_PATH = RESULTS_DIR / "17e_results.json"
FRONTEND = "http://localhost:3000"
REAL_MODEL = "scnet/SCNet-Max"


class Env:
    """A service on a scripted model, with auth on, in a temporary directory."""

    def __init__(
        self,
        model_delay=0.2,
        daily_tokens=10**9,
        max_running=5,
        burst=1000,
        ttl=60,
        telemetry=None,
    ):
        self.dir = Path(tempfile.mkdtemp(prefix="17e_", dir=ROOT / "devenv_temp"))
        comments = CommentStore(self.dir / "comments.sqlite")
        agent = w17d.scripted_by_task(comments, model_delay)
        self.security = Security(
            keys=KeyStore(self.dir / "keys.sqlite"),
            limiter=RateLimiter(per_minute=60, burst=burst),
            usage=UsageStore(self.dir / "usage.sqlite"),
            streams=StreamTokens(secrets.token_bytes(32), ttl=ttl),
            daily_tokens=daily_tokens,
            max_running=max_running,
        )
        self.repos = RepoService(RepoStore(self.dir / "repos.sqlite"), agent)
        self.tasks = TaskService(
            TaskStore(self.dir / "tasks.sqlite", wal=True),
            self.dir / "checkpoints.sqlite",
            self.repos,
            agent,
            workers=8,
            usage_hook=self.security.usage.add,
        )
        self.app = create_app(
            ProductService(lambda: None, "unused"),
            self.repos,
            self.tasks,
            security=self.security,
            cors_origins=(FRONTEND,),
            max_body_size=64 * 1024,
            telemetry=telemetry,
        )
        self.client = TestClient(self.app, raise_server_exceptions=False)
        self.alice = self.security.keys.issue("alice")
        self.bob = self.security.keys.issue("bob")
        self.admin = self.security.keys.issue("ops", "admin")

    def h(self, key):
        return {"Authorization": f"Bearer {key}"}

    def submit(self, key, question="q") -> str:
        r = self.client.post(
            "/v1/repos/httpx/tasks", json={"question": question}, headers=self.h(key)
        )
        assert r.status_code == 202, r.text
        return r.json()["id"]

    def wait(
        self, task_id, statuses=("succeeded", "failed", "cancelled", "awaiting_input")
    ):
        while self.tasks.get(task_id)["status"] not in statuses:
            time.sleep(0.05)

    def close(self):
        self.tasks.executor.shutdown(wait=True)
        self.repos.executor.shutdown(wait=True)
        shutil.rmtree(self.dir)


def row(r, expected) -> dict:
    body = (
        r.json() if r.headers.get("content-type", "").startswith("application") else {}
    )
    body = body if isinstance(body, dict) else {}
    return {
        "status": r.status_code,
        "expected": expected,
        "type": body.get("type"),
        "detail": str(body.get("detail"))[:120] if body.get("detail") else None,
    }


# ---------- Part A ----------


def attacks() -> dict:
    env = Env()
    c, rows = env.client, {}
    try:
        task = env.submit(env.alice)
        env.wait(task, ("awaiting_input",))
        alice_key_id = env.alice.split("_")[1]
        revoked = env.security.keys.issue("carol")
        env.security.keys.revoke(revoked.split("_")[1])
        bad_secret = env.alice.rsplit("_", 1)[0] + "_" + "x" * 43
        rows["no_key"] = row(c.get("/v1/repos"), 401)
        rows["malformed_key"] = row(c.get("/v1/repos", headers=env.h("abc")), 401)
        rows["wrong_secret"] = row(c.get("/v1/repos", headers=env.h(bad_secret)), 401)
        rows["revoked_key"] = row(c.get("/v1/repos", headers=env.h(revoked)), 401)
        rows["x_api_key_header"] = row(
            c.get("/v1/repos", headers={"X-API-Key": env.alice}), 200
        )
        rows["owner_reads_task"] = row(
            c.get(f"/v1/tasks/{task}", headers=env.h(env.alice)), 200
        )
        rows["bola_get"] = row(c.get(f"/v1/tasks/{task}", headers=env.h(env.bob)), 404)
        rows["bola_events"] = row(
            c.get(f"/v1/tasks/{task}/events", headers=env.h(env.bob)), 404
        )
        rows["bola_cancel"] = row(
            c.post(f"/v1/tasks/{task}/cancel", headers=env.h(env.bob)), 404
        )
        rows["bola_decision"] = row(
            c.post(
                f"/v1/tasks/{task}/decision",
                json={"decisions": [{"type": "approve"}]},
                headers=env.h(env.bob),
            ),
            404,
        )
        rows["bola_stream_token"] = row(
            c.post(f"/v1/tasks/{task}/stream-token", headers=env.h(env.bob)), 404
        )
        rows["unknown_task_same_answer"] = row(
            c.get("/v1/tasks/0123456789abcdef", headers=env.h(env.bob)), 404
        )
        try:
            with c.websocket_connect(
                f"/v1/tasks/{task}/ws", headers=env.h(env.bob)
            ) as ws:
                ws.receive_json()
            ws_code = None
        except Exception as e:  # noqa: BLE001 - the close code is what we want to see
            ws_code = getattr(e, "code", repr(e))
        rows["bola_websocket"] = {"status": ws_code, "expected": 4404}
        try:
            with c.websocket_connect(f"/v1/tasks/{task}/ws") as ws:
                ws.receive_json()
            ws_code = None
        except Exception as e:  # noqa: BLE001
            ws_code = getattr(e, "code", repr(e))
        rows["websocket_no_credentials"] = {"status": ws_code, "expected": 4401}
        local = {"source": {"type": "local", "path": "src"}, "package": "framework"}
        rows["user_imports_local_dir"] = row(
            c.post("/v1/repos", json=local, headers=env.h(env.alice)), 403
        )
        rows["admin_imports_local_dir"] = row(
            c.post("/v1/repos", json=local, headers=env.h(env.admin)), 202
        )
        big = {"question": "x" * (1024 * 1024)}
        rows["one_mb_body"] = row(
            c.post("/v1/repos/httpx/tasks", json=big, headers=env.h(env.alice)), 413
        )
        token = c.post(
            f"/v1/tasks/{task}/stream-token", headers=env.h(env.alice)
        ).json()["token"]
        other = env.submit(env.bob)
        forged = token[:-4] + ("0000" if not token.endswith("0000") else "1111")
        rows["stream_token_ok"] = {
            "status": stream_status(c, task, token),
            "expected": 200,
        }
        rows["stream_token_forged"] = {
            "status": stream_status(c, task, forged),
            "expected": 401,
        }
        rows["stream_token_other_task"] = {
            "status": stream_status(c, other, token),
            "expected": 401,
        }
        short = Env(ttl=1)
        t2 = short.submit(short.alice)
        tok2 = short.client.post(
            f"/v1/tasks/{t2}/stream-token", headers=short.h(short.alice)
        ).json()["token"]
        time.sleep(2.2)
        rows["stream_token_expired"] = {
            "status": stream_status(short.client, t2, tok2),
            "expected": 401,
        }
        short.close()
        secret = env.alice.split("_", 2)[2]
        raw = (env.dir / "keys.sqlite").read_bytes()
        rows["plaintext_key_in_db"] = {
            "status": secret.encode() in raw,
            "expected": False,
        }
        rows["key_id_in_db"] = {
            "status": alice_key_id.encode() in raw,
            "expected": True,
        }
    finally:
        env.close()
    for name, r in rows.items():
        r["ok"] = r["status"] == r["expected"]
        print(
            f"  {'PASS' if r['ok'] else 'FAIL'} {name}: {r['status']} {r.get('type') or ''} {r.get('detail') or ''}"
        )
    return {
        "rows": rows,
        "passed": sum(r["ok"] for r in rows.values()),
        "total": len(rows),
    }


def stream_status(client, task_id, token) -> int:
    with client.stream("GET", f"/v1/tasks/{task_id}/events?stream_token={token}") as r:
        return r.status_code


# ---------- Part B ----------


def limits() -> dict:
    out = {}
    env = Env(burst=20)
    try:
        codes, retry = [], None
        for _ in range(30):
            r = env.client.get("/v1/repos", headers=env.h(env.alice))
            codes.append(r.status_code)
            retry = r.headers.get("retry-after") or retry
        out["burst"] = {
            "ok": codes.count(200),
            "limited": codes.count(429),
            "first_429_at": codes.index(429) + 1 if 429 in codes else None,
            "retry_after": retry,
            "bob_unaffected": env.client.get(
                "/v1/repos", headers=env.h(env.bob)
            ).status_code,
        }
        time.sleep(2.1)
        out["burst"]["after_2s"] = [
            env.client.get("/v1/repos", headers=env.h(env.alice)).status_code
            for _ in range(3)
        ]
    finally:
        env.close()
    env = Env(daily_tokens=1000)
    try:
        env.security.usage.add("alice", 1000)
        r = env.client.post(
            "/v1/repos/httpx/tasks", json={"question": "q"}, headers=env.h(env.alice)
        )
        out["token_quota"] = {
            **row(r, 429),
            "retry_after_s": int(r.headers.get("retry-after", 0)),
        }
        r = env.client.post(
            "/v1/repos/httpx/tasks", json={"question": "q"}, headers=env.h(env.bob)
        )
        out["token_quota"]["bob"] = r.status_code
    finally:
        env.close()
    env = Env(model_delay=2.0, max_running=2)
    try:
        first = [env.submit(env.alice) for _ in range(2)]
        r = env.client.post(
            "/v1/repos/httpx/tasks", json={"question": "q"}, headers=env.h(env.alice)
        )
        out["running_limit"] = {
            **row(r, 429),
            "retry_after": r.headers.get("retry-after"),
        }
        for t in first:
            env.wait(t, ("awaiting_input",))
        r = env.client.post(
            "/v1/repos/httpx/tasks", json={"question": "q"}, headers=env.h(env.alice)
        )
        out["running_limit"]["after_both_wait_for_approval"] = r.status_code
    finally:
        env.close()
    out["accounting"] = accounting()
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return out


def accounting() -> dict:
    """Real model: does the usage table charge what the task's model_end events say it spent?"""
    ensure_quota({REAL_MODEL: 20_000})
    data = Path(tempfile.mkdtemp(prefix="17e_real_", dir=ROOT / "devenv_temp"))
    from week17_backend.service.main import (
        build_app,
    )  # importing main builds its default app once

    app = build_app(REAL_MODEL, "v2", data, auth=True)
    keys = app.state.security.keys
    key = keys.issue("alice")
    client = TestClient(app)
    h = {"Authorization": f"Bearer {key}"}
    try:
        r = client.post(
            "/v1/repos/httpx/tasks",
            json={"question": "改了 Client.send 会影响哪些方法? 只看 1 跳。"},
            headers=h,
        )
        task_id = r.json()["id"]
        while app.state.tasks.get(task_id)["status"] not in (
            "succeeded",
            "failed",
            "awaiting_input",
            "cancelled",
        ):
            time.sleep(0.5)
        time.sleep(0.5)
        events = app.state.tasks.store.events_after(task_id, limit=None)
        spent = sum(
            e["input_tokens"] + e["output_tokens"]
            for e in events
            if e["type"] == "model_end"
        )
        out = {
            "model": REAL_MODEL,
            "provider": split(REAL_MODEL)[0].name,
            "status": app.state.tasks.get(task_id)["status"],
            "events_tokens": spent,
            "charged": app.state.security.usage.today("alice"),
            "model_calls": sum(1 for e in events if e["type"] == "model_end"),
        }
        r = client.post(
            "/v1/repos/httpx/ask",
            json={"question": "httpx 的默认超时是多少秒?"},
            headers=h,
        )
        body = r.json()
        out["sync_ask_tokens"] = body["prompt_tokens"] + body["completion_tokens"]
        out["charged_after_ask"] = app.state.security.usage.today("alice")
    finally:
        app.state.tasks.executor.shutdown(wait=True)
        app.state.repos.executor.shutdown(wait=True)
        shutil.rmtree(data)
    return out


# ---------- Part C ----------


def cors() -> dict:
    env = Env()
    out = {}
    try:
        for origin in (FRONTEND, "https://evil.example"):
            pre = env.client.options(
                "/v1/repos",
                headers={
                    "Origin": origin,
                    "Access-Control-Request-Method": "GET",
                    "Access-Control-Request-Headers": "authorization",
                },
            )
            simple = env.client.get(
                "/v1/repos", headers={"Origin": origin, **env.h(env.alice)}
            )
            out[origin] = {
                "preflight_status": pre.status_code,
                "preflight_allow_origin": pre.headers.get(
                    "access-control-allow-origin"
                ),
                "preflight_allow_headers": pre.headers.get(
                    "access-control-allow-headers"
                ),
                "get_status": simple.status_code,
                "get_allow_origin": simple.headers.get("access-control-allow-origin"),
                "get_expose_headers": simple.headers.get(
                    "access-control-expose-headers"
                ),
            }
    finally:
        env.close()
    print(json.dumps(out, indent=1))
    return out


# ---------- Part D ----------


class Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def observe() -> dict:
    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    capture = Capture()
    logger = logging.getLogger("service.access")
    logger.addHandler(capture)
    logger.setLevel(logging.INFO)
    env = Env(telemetry={"tracer_provider": provider})
    try:
        task = env.submit(env.alice)
        env.wait(task, ("awaiting_input",))
        env.client.get(f"/v1/tasks/{task}", headers=env.h(env.alice))
        env.client.get(f"/v1/tasks/{task}", headers=env.h(env.bob))
        env.client.get("/v1/repos")
        provider.force_flush()
        spans = memory.get_finished_spans()
        secrets_ = [k.split("_", 2)[2] for k in (env.alice, env.bob)]
        span_text = json.dumps(
            [{"name": s.name, "attributes": dict(s.attributes or {})} for s in spans],
            default=str,
        )
        lines = [json.loads(x) for x in capture.lines]
        trace_ids = {format(s.context.trace_id, "032x") for s in spans}
        out = {
            "log_lines": lines,
            "log_has_secret": any(s in json.dumps(lines) for s in secrets_),
            "log_has_task_id": task in json.dumps(lines),
            "span_names": sorted({s.name for s in spans}),
            "span_attribute_keys": sorted(
                {k for s in spans for k in (s.attributes or {})}
            ),
            "spans_have_secret": any(s in span_text for s in secrets_),
            "spans_have_authorization_header": "authorization" in span_text.lower(),
            "log_trace_ids_found_in_spans": sum(
                1 for x in lines if x.get("trace_id") in trace_ids
            ),
            "request_id_attribute_set": "request.id" in span_text,
        }
    finally:
        env.close()
        logger.removeHandler(capture)
    print(json.dumps({k: v for k, v in out.items() if k != "log_lines"}, indent=1))
    for x in out["log_lines"]:
        print("  ", json.dumps(x))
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
        json.dumps(results, ensure_ascii=False, indent=1, default=str), encoding="utf-8"
    )


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "attacks"
    parts = {"attacks": attacks, "limits": limits, "cors": cors, "observe": observe}
    for name in parts if cmd == "all" else [cmd]:
        print(f"== {name}")
        save(name, parts[name]())


if __name__ == "__main__":
    main()


# 讲给我听(检查题):
# 1. API Key 为什么只存哈希? 这里为什么用 SHA-256 就够, 而存用户密码时要用 bcrypt / argon2?
# 2. 用户 B 拿用户 A 的任务 id 来查, 为什么返回 404 而不是 403? 本服务里有几个接口要做这个检查? 漏掉一个会怎样?
# 3. 只按"每分钟请求数"限流, 对这个产品为什么不够? Part B 里的三种 429 各防的是什么?
# 4. 配了 CORS 白名单之后, 攻击者还能不能用 curl 调接口? CORS 到底保护的是什么?
# 5. 浏览器的 EventSource 为什么不直接在 URL 里带 API Key(?key=...), 而要换一个 stream token? 它比直接带 key 好在哪?
