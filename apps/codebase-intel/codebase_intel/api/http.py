"""
http.py - HTTP 适配层: 把 ProductService / RepoService / TaskService 接到 FastAPI 上

- 请求 / 响应都是 Pydantic 模型, Swagger(/docs)从它们生成
- 错误统一用 RFC 9457 problem details(`application/problem+json`: type / title / status / detail), 都带 request_id;
  500 不把异常内容返回给客户端(可能含路径、key 片段), 只写进服务端日志
- ProductService 放在 app.state 上, 路由通过依赖注入拿; 测试可以换掉 app.state.service 或用 dependency_overrides
- /v1/ask 是 `def` 路由: Agent 是同步代码, FastAPI 会把 def 路由放进线程池执行, 不堵事件循环(17a 实验)
- 17e: security 不为 None 时, /v1 下的接口都要 API Key; 任务只有提交者能看(别人的任务一律 404, 不暴露是否存在);
  花模型额度的接口先查当天 token 用量和同时运行的任务数; 访问日志每个请求一行 JSON, 不记录 Authorization
"""

import asyncio
import json
import logging
import signal
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    Query,
    Request,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent
from opentelemetry import trace
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..domain.answer import Answer
from ..domain.diffs import (
    MAX_DIFF_BYTES,
    DiffRejected,
    changed_definitions,
    parse_unified_diff,
)
from ..domain.pr_report import build_report, render_markdown
from ..runtime import otel
from ..runtime.feedback import regression_candidate
from ..runtime.repos import (
    LocalSource,
    RepoNotFound,
    RepoNotReady,
    RepoRejected,
    RepoService,
    RepoSpec,
    SourceNotFound,
    read_snippet,
)
from ..runtime.service import ModelUnavailable, ProductService
from ..runtime.tasks import Overloaded, TaskConflict, TaskNotFound, TaskService
from .mcp import McpAuth
from .security import AuthError, Forbidden, Principal, RateLimited, Security

log = logging.getLogger("service")
access_log = logging.getLogger("service.access")
ANONYMOUS = Principal(owner="anonymous", role="admin", key_id="-")

RETRY_AFTER_SECONDS = 30
SSE_POLL_SECONDS = 0.1
SSE_RETRY_MS = 2000
WS_PING_SECONDS = 15


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(
        min_length=1,
        max_length=2000,
        description="关于 httpx 代码库的问题, 如: 改了 Client.send 会影响哪些方法?",
    )


class Problem(BaseModel):
    type: str
    title: str
    status: int
    detail: str
    request_id: str


def problem(
    request: Request, status: int, type_: str, title: str, detail: str, headers=None
) -> JSONResponse:
    body = Problem(
        type=type_,
        title=title,
        status=status,
        detail=detail,
        request_id=request.state.request_id,
    )
    return JSONResponse(
        body.model_dump(),
        status_code=status,
        media_type="application/problem+json",
        headers=headers,
    )


class RepoOut(BaseModel):
    id: str
    label: str
    status: str = Field(
        description="queued / cloning / parsing / embedding / ready / failed"
    )
    progress: dict = Field(description="当前阶段的进度, 如 embedding 的 done / total")
    stats: dict = Field(
        description="ready 之后: 模块、函数、类、调用边(按 confirmed / inferred / unresolved)、文档块数"
    )
    error: str | None
    spec: dict


class RepoAsk(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=2000)


class SourceSnippet(BaseModel):
    path: str
    line: int
    start: int
    end: int
    total_lines: int
    language: Literal["python", "markdown"]
    lines: list[str] = Field(description="第 start 到 end 行")


class ChangedSymbol(BaseModel):
    qualname: str
    location: str


class FeedbackIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rating: Literal["up", "down"]
    comment: str | None = Field(None, max_length=500)


class FeedbackOut(BaseModel):
    task_id: str
    rating: Literal["up", "down"]
    comment: str | None
    ts: float


DIFF_SUFFIXES = (".diff", ".patch", ".txt")


class PrReportOut(BaseModel):
    risk: Literal["low", "medium", "high"]
    reasons: list[str]
    report: dict = Field(
        description="结构化报告(domain.pr_report.Report): 改动的函数、调用者、测试、清单"
    )
    markdown: str = Field(description="可以直接贴进 PR 评论的 Markdown")


def pr_report_for(index, text: str, depth: int) -> dict:
    """Static tests only: coverage data is too big for this endpoint's body limit (the CLI / Action reads it)."""
    report = build_report(
        text, index.graph, depth=depth, static_tests=index.tests_reaching
    )
    return {
        "risk": report.risk,
        "reasons": report.reasons,
        "report": report.to_dict(),
        "markdown": render_markdown(report),
    }


def diff_question(changed: list, depth: int) -> str:
    listed = "、".join(
        f"`{d.qualname.split('.', 2)[-1]}`({d.path}:{d.lineno})" for d in changed[:20]
    )
    return (
        f"这次代码改动修改了: {listed}。{depth} 跳以内(只算静态分析确认的调用), 哪些方法会受影响? "
        "证据表里每个受影响方法一行, 证据写它定义所在的 文件:行号。"
    )


class TaskSubmit(RepoAsk):
    parent_id: str | None = Field(
        None,
        max_length=64,
        description="重新生成 / 编辑后重发时, 被替代的那个任务的 id(只能是自己的任务)",
    )


class TaskOut(BaseModel):
    id: str
    repo_id: str | None
    parent_id: str | None = Field(
        None, description="这个任务是从哪个任务重新生成或编辑出来的"
    )
    question: str
    status: str = Field(
        description="pending / running / cancelling / succeeded / failed / cancelled / stopped / interrupted"
    )
    result: dict | None = Field(
        description="结束后的进度报告(第 15 周 progress_report)"
    )
    created_at: float
    updated_at: float


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["approve", "edit", "reject"]
    args: dict | None = Field(None, description="edit 时的新参数")
    message: str | None = Field(None, description="reject 时告诉模型的原因")


class DecisionBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decisions: list[Decision] = Field(
        min_length=1,
        description="每个待批准的工具调用一个, 顺序和 interrupt 事件里的 action_requests 相同",
    )


class WsCommand(BaseModel):
    """Client -> server frames on the task WebSocket."""

    model_config = ConfigDict(extra="forbid")
    type: Literal["cancel", "decision", "pong"]
    decisions: list[Decision] | None = None


class LoginIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class Me(BaseModel):
    username: str
    role: Literal["user", "admin"]


class SessionOut(BaseModel):
    token: str = Field(
        description="会话 token(cis_...): 放进 Authorization: Bearer; BFF 把它存进 httpOnly cookie"
    )
    expires_at: float
    user: Me


def get_service(request: Request) -> ProductService:
    return request.app.state.service


def get_repos(request: Request) -> RepoService:
    return request.app.state.repos


ServiceDep = Annotated[ProductService, Depends(get_service)]
ReposDep = Annotated[RepoService, Depends(get_repos)]


def get_tasks(request: Request) -> TaskService:
    return request.app.state.tasks


TasksDep = Annotated[TaskService, Depends(get_tasks)]


def bearer(headers) -> str | None:
    auth = headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return headers.get("x-api-key")


def current_user(request: Request) -> Principal:
    security: Security | None = request.app.state.security
    if security is None:
        return ANONYMOUS
    token = bearer(request.headers)
    if not token:
        raise AuthError("missing API key: send Authorization: Bearer <key>")
    user, limiter, bucket = security.authenticate(token)
    request.state.key_id = user.key_id
    limiter.check(bucket)
    return user


UserDep = Annotated[Principal, Depends(current_user)]


def stream_user(
    request: Request, task_id: str, stream_token: str | None = None
) -> Principal:
    """EventSource cannot send headers: a stream token from POST /v1/tasks/{id}/stream-token works too."""
    security: Security | None = request.app.state.security
    if security is None or not stream_token:
        return current_user(request)
    owner = security.streams.verify(stream_token, task_id)
    request.state.key_id = "stream-token"
    return Principal(owner=owner, role="user", key_id="stream-token")


def spender(request: Request, user: UserDep) -> Principal:
    """For routes that spend model tokens: today's quota and the running-task limit."""
    security: Security | None = request.app.state.security
    if security is not None:
        tasks = request.app.state.tasks
        security.check_spend(user, tasks.active_count(user.owner) if tasks else 0)
    return user


SpenderDep = Annotated[Principal, Depends(spender)]


def owned(task: dict, user: Principal) -> dict:
    """Another owner's task is reported as missing, not forbidden: a 403 would confirm the id exists."""
    if user is not ANONYMOUS and task["owner"] != user.owner:
        raise TaskNotFound(task["id"])
    return task


def existing_task(task_id: str, tasks: TasksDep, user: UserDep) -> dict:
    """Resolved before an SSE response starts, so an unknown id is a 404 and not a broken stream."""
    return owned(tasks.get(task_id), user)


def streamable_task(
    task_id: str,
    tasks: TasksDep,
    user: Annotated[Principal, Depends(stream_user)],
) -> dict:
    return owned(tasks.get(task_id), user)


def charge(request: Request, user: Principal, answer: Answer) -> Answer:
    security: Security | None = request.app.state.security
    if security is not None:
        security.usage.add(user.owner, answer.prompt_tokens + answer.completion_tokens)
    return answer


def watch_shutdown_signals(tasks: TaskService) -> None:
    """17f: uvicorn runs the lifespan shutdown only after open connections close, and SSE connections stay open until
    their task ends. Chaining uvicorn's SIGTERM / SIGINT handler sets the stop flag at once: streams close (clients
    reconnect elsewhere with Last-Event-ID) and running tasks stop at their next step."""
    if threading.current_thread() is not threading.main_thread():
        return
    for sig in (signal.SIGTERM, signal.SIGINT):
        previous = signal.getsignal(sig)
        if not callable(previous):
            continue

        def handler(signum, frame, previous=previous):
            tasks.stopping.set()
            previous(signum, frame)

        signal.signal(sig, handler)


def create_app(
    service: ProductService,
    repos: RepoService | None = None,
    tasks: TaskService | None = None,
    security: Security | None = None,
    cors_origins: tuple[str, ...] = (),
    max_body_size: int | None = None,
    telemetry: dict | None = None,
    shutdown_grace: float = 20,
    mcp=None,
) -> FastAPI:
    """mcp (17g): a FastMCP server mounted at /mcp/ behind the same API keys."""
    mcp_app = mcp.streamable_http_app() if mcp is not None else None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        """17f: resume what a previous process left unfinished; on shutdown let running tasks stop between steps."""
        if tasks is not None:
            resumed = await run_in_threadpool(tasks.recover)
            log.info("startup: resumed %d task(s)", len(resumed))
            watch_shutdown_signals(tasks)
        if mcp is not None:
            async with mcp.session_manager.run():
                yield
        else:
            yield
        if tasks is not None:
            left = await run_in_threadpool(tasks.shutdown, shutdown_grace)
            log.info("shutdown: %s", left)
        # 19e: spans wait in the exporter's batch; without this the last task's trace can be lost on SIGTERM
        otel.flush()
        if repos is not None:
            repos.executor.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(
        lifespan=lifespan,
        title="Codebase Intelligence API",
        version="0.1.0",
        description="AI 代码库理解与变更影响分析(北极星产品后端)",
        max_body_size=max_body_size,
        telemetry=telemetry,
    )
    app.state.service = service
    app.state.repos = repos
    app.state.tasks = tasks
    app.state.security = security
    if mcp_app is not None:
        app.mount("/mcp", McpAuth(mcp_app, security))
    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(cors_origins),
            allow_methods=["GET", "POST"],
            allow_headers=[
                "Authorization",
                "Content-Type",
                "Last-Event-ID",
                "X-Request-ID",
            ],
            expose_headers=["X-Request-ID", "Location", "Retry-After"],
        )

    @app.middleware("http")
    async def request_id(request: Request, call_next):
        request.state.request_id = (
            request.headers.get("x-request-id") or uuid.uuid4().hex
        )[:64]
        start = time.perf_counter()
        status = 500
        span = trace.get_current_span()
        span.set_attribute("request.id", request.state.request_id)
        context = span.get_span_context()
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["x-request-id"] = request.state.request_id
            return response
        finally:
            route = request.scope.get("route")
            access_log.info(
                json.dumps(
                    {
                        "ts": round(time.time(), 3),
                        "request_id": request.state.request_id,
                        "method": request.method,
                        # the route template (/v1/tasks/{task_id}), not the raw path: ids and query strings stay out
                        "route": getattr(route, "path", None),
                        "status": status,
                        "ms": round((time.perf_counter() - start) * 1000, 1),
                        "key_id": getattr(request.state, "key_id", None),
                        "trace_id": format(context.trace_id, "032x")
                        if context.is_valid
                        else None,
                    }
                )
            )

    @app.exception_handler(AuthError)
    async def auth_error(request: Request, exc: AuthError):
        return problem(
            request,
            401,
            "unauthorized",
            "Unauthorized",
            str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        )

    @app.exception_handler(Forbidden)
    async def forbidden(request: Request, exc: Forbidden):
        return problem(request, 403, "forbidden", "Forbidden", str(exc))

    @app.exception_handler(RateLimited)
    async def rate_limited(request: Request, exc: RateLimited):
        return problem(
            request,
            429,
            exc.kind,
            "Too many requests",
            str(exc),
            headers={"Retry-After": str(exc.retry_after)},
        )

    @app.exception_handler(ModelUnavailable)
    async def model_unavailable(request: Request, exc: ModelUnavailable):
        log.warning(
            "model unavailable request_id=%s: %s", request.state.request_id, exc
        )
        if exc.retryable:
            return problem(
                request,
                503,
                "model-unavailable",
                "Model temporarily unavailable",
                "The model could not be reached after retries. Try again later.",
                headers={"Retry-After": str(RETRY_AFTER_SECONDS)},
            )
        return problem(
            request,
            503,
            "model-quota-exhausted",
            "Model quota exhausted",
            "The configured model has no quota left; retrying will not help.",
        )

    @app.exception_handler(RepoRejected)
    async def repo_rejected(request: Request, exc: RepoRejected):
        return problem(request, 422, "repo-rejected", "Repository rejected", str(exc))

    @app.exception_handler(RepoNotFound)
    async def repo_not_found(request: Request, exc: RepoNotFound):
        return problem(request, 404, "repo-not-found", "Repository not found", str(exc))

    @app.exception_handler(SourceNotFound)
    async def source_not_found(request: Request, exc: SourceNotFound):
        return problem(
            request, 404, "source-not-found", "Source not found", "No such file or line"
        )

    @app.exception_handler(DiffRejected)
    async def diff_rejected(request: Request, exc: DiffRejected):
        return problem(request, 422, "diff-rejected", "Diff rejected", str(exc))

    @app.exception_handler(RepoNotReady)
    async def repo_not_ready(request: Request, exc: RepoNotReady):
        return problem(
            request,
            409,
            "repo-not-ready",
            "Repository not ready",
            f"{exc}; poll GET /v1/repos/{{id}} until status is ready",
        )

    @app.exception_handler(TaskNotFound)
    async def task_not_found(request: Request, exc: TaskNotFound):
        return problem(request, 404, "task-not-found", "Task not found", str(exc))

    @app.exception_handler(Overloaded)
    async def overloaded(request: Request, exc: Overloaded):
        return problem(
            request,
            503,
            "overloaded",
            "Service busy",
            str(exc),
            headers={"Retry-After": str(exc.retry_after)},
        )

    @app.exception_handler(TaskConflict)
    async def task_conflict(request: Request, exc: TaskConflict):
        return problem(
            request, 409, "task-conflict", "Task not in the right state", str(exc)
        )

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        fields = "; ".join(
            f"{'.'.join(map(str, e['loc'][1:]))}: {e['msg']}" for e in exc.errors()
        )
        return problem(request, 422, "invalid-request", "Invalid request", fields)

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception):
        log.exception("unhandled error request_id=%s", request.state.request_id)
        return problem(
            request,
            500,
            "internal-error",
            "Internal error",
            "Unexpected server error; quote the request_id when reporting it.",
        )

    @app.get("/health")
    async def health() -> dict:
        """Liveness: the process answers. A failing check means "restart me"."""
        return {"status": "ok"}

    @app.get("/ready")
    async def ready() -> JSONResponse:
        """Readiness: can take new work now (not draining, queue not full). A failing check means "send traffic
        elsewhere for a while", not "restart"."""
        state = tasks.readiness() if tasks is not None else {"ready": True}
        return JSONResponse(state, status_code=200 if state["ready"] else 503)

    @app.post(
        "/v1/ask",
        responses={
            422: {"model": Problem},
            503: {"model": Problem},
            500: {"model": Problem},
        },
    )
    def ask(
        body: AskRequest, service: ServiceDep, user: SpenderDep, request: Request
    ) -> Answer:
        """同步问答: 一次请求跑完整个 Agent(十几秒到一两分钟)。长任务用 17c 的任务接口。"""
        return charge(request, user, service.ask(body.question))

    @app.post(
        "/v1/auth/login",
        responses={401: {"model": Problem}, 404: {"model": Problem}},
    )
    def login(body: LoginIn, request: Request) -> SessionOut:
        """19a: 用户名密码换一个会话 token(8 小时)。用户不存在和密码错误返回同一句话。"""
        security: Security | None = request.app.state.security
        if security is None or security.accounts is None:
            return problem(
                request, 404, "not-found", "Not Found", "password login is not enabled"
            )
        if security.login_limiter is not None:
            security.login_limiter.check(f"login:{body.username}")
        token, expires, user = security.accounts.login(body.username, body.password)
        request.state.key_id = user.key_id
        return SessionOut(
            token=token,
            expires_at=expires,
            user=Me(username=user.owner, role=user.role),
        )

    @app.post("/v1/auth/logout", status_code=204)
    def logout(request: Request, user: UserDep) -> Response:
        """结束当前会话(之后同一个 token 一律 401)。用 API Key 调用时什么也不做。"""
        security: Security | None = request.app.state.security
        if (
            security is not None
            and security.accounts is not None
            and user.key_id.startswith("s-")
        ):
            security.accounts.logout(user.key_id)
        return Response(status_code=204)

    @app.get("/v1/auth/me")
    def me(user: UserDep) -> Me:
        return Me(username=user.owner, role=user.role)

    if repos is None:
        return app

    @app.post("/v1/repos", status_code=202, responses={422: {"model": Problem}})
    def submit_repo(
        spec: RepoSpec, repos: ReposDep, response: Response, user: UserDep
    ) -> RepoOut:
        """提交一个仓库; 校验通过后在后台索引, 立刻返回 202。同一来源重复提交返回同一个 id, 不重复索引。
        本机目录(type=local)只有 admin 能提交: 它读的是服务端的磁盘。"""
        if isinstance(spec.source, LocalSource) and user.role != "admin":
            raise Forbidden("only admins can import a local directory")
        repo = repos.submit(spec)
        response.headers["Location"] = f"/v1/repos/{repo['id']}"
        return RepoOut(**{k: repo[k] for k in RepoOut.model_fields})

    @app.get("/v1/repos")
    def list_repos(repos: ReposDep, user: UserDep) -> list[RepoOut]:
        return [
            RepoOut(**{k: r[k] for k in RepoOut.model_fields}) for r in repos.list()
        ]

    @app.get("/v1/repos/{repo_id}", responses={404: {"model": Problem}})
    def get_repo(repo_id: str, repos: ReposDep, user: UserDep) -> RepoOut:
        repo = repos.get(repo_id)
        return RepoOut(**{k: repo[k] for k in RepoOut.model_fields})

    @app.get(
        "/v1/repos/{repo_id}/map",
        responses={404: {"model": Problem}, 409: {"model": Problem}},
    )
    def repo_map(repo_id: str, repos: ReposDep, user: UserDep) -> list[dict]:
        """仓库地图: 每个模块的公开函数和类(确定性生成, 给前端做导航)。"""
        return repos.index(repo_id).repo_map()

    @app.get(
        "/v1/repos/{repo_id}/source",
        responses={404: {"model": Problem}, 409: {"model": Problem}},
    )
    def source(
        repo_id: str,
        repos: ReposDep,
        user: UserDep,
        path: Annotated[str, Query(max_length=300)],
        line: Annotated[int, Query(ge=1)] = 1,
    ) -> SourceSnippet:
        """证据里引用的 文件:行号 附近的源码(前后各 20 行), 前端点证据时打开; 只读仓库里的 .py / .md 文件。"""
        return SourceSnippet(**read_snippet(repos.index(repo_id), path, line))

    @app.post(
        "/v1/repos/{repo_id}/ask",
        responses={
            404: {"model": Problem},
            409: {"model": Problem},
            503: {"model": Problem},
        },
    )
    def ask_repo(
        repo_id: str, body: RepoAsk, repos: ReposDep, user: SpenderDep, request: Request
    ) -> Answer:
        return charge(request, user, repos.ask(repo_id, body.question))

    if tasks is None:
        return app

    @app.post(
        "/v1/repos/{repo_id}/tasks",
        status_code=202,
        responses={404: {"model": Problem}, 409: {"model": Problem}},
    )
    def submit_task(
        repo_id: str,
        body: TaskSubmit,
        tasks: TasksDep,
        response: Response,
        user: SpenderDep,
    ) -> TaskOut:
        """提交一个长任务(影响分析等), 立刻返回 202; 进度用 GET /v1/tasks/{id}/events(SSE)订阅。"""
        task = tasks.submit(
            repo_id, body.question, owner=user.owner, parent_id=body.parent_id
        )
        response.headers["Location"] = f"/v1/tasks/{task['id']}"
        return TaskOut(**task)

    @app.post(
        "/v1/repos/{repo_id}/diff",
        status_code=202,
        responses={
            404: {"model": Problem},
            409: {"model": Problem},
            422: {"model": Problem},
        },
    )
    async def submit_diff(
        repo_id: str,
        diff: Annotated[
            UploadFile, File(description="git diff / .patch 文件, 最大 60 KB")
        ],
        tasks: TasksDep,
        repos: ReposDep,
        user: SpenderDep,
        depth: Annotated[int, Form(ge=1, le=3)] = 2,
    ) -> dict:
        """上传一个 diff: 服务端按调用图找出它改了哪些函数 / 方法(不用模型), 再提交一个影响分析任务。"""
        name = diff.filename or ""
        if not name.lower().endswith(DIFF_SUFFIXES):
            raise DiffRejected(f"expected a {' / '.join(DIFF_SUFFIXES)} file")
        raw = await diff.read(MAX_DIFF_BYTES + 1)
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as e:
            raise DiffRejected("the diff is not UTF-8 text") from e
        files = parse_unified_diff(text)
        index = await run_in_threadpool(repos.index, repo_id)
        changed, ignored = changed_definitions(index.graph, files)
        if not changed:
            raise DiffRejected(
                "no function or method of this repository is changed"
                + (
                    f" (files not in the repository: {', '.join(ignored[:5])})"
                    if ignored
                    else ""
                )
            )
        task = await run_in_threadpool(
            tasks.submit, repo_id, diff_question(changed, depth), user.owner
        )
        report = await run_in_threadpool(pr_report_for, index, text, depth)
        return {
            "task": TaskOut(**task).model_dump(),
            "changed": [
                ChangedSymbol(
                    qualname=d.qualname, location=f"{d.path}:{d.lineno}"
                ).model_dump()
                for d in changed
            ],
            "ignored_files": ignored,
            "report": report,
        }

    @app.post(
        "/v1/repos/{repo_id}/pr-report",
        responses={
            404: {"model": Problem},
            409: {"model": Problem},
            422: {"model": Problem},
        },
    )
    async def pr_report(
        repo_id: str,
        diff: Annotated[
            UploadFile, File(description="git diff / .patch 文件, 最大 60 KB")
        ],
        repos: ReposDep,
        user: UserDep,
        depth: Annotated[int, Form(ge=1, le=3)] = 2,
    ) -> PrReportOut:
        """19f: 变更影响报告, 完全不用模型(不花 token): 改了哪些函数、谁调用它们、哪些测试会跑到、风险等级、评审检查清单。
        测试来自调用图(覆盖率数据要用命令行 / GitHub Action 提供)。"""
        name = diff.filename or ""
        if not name.lower().endswith(DIFF_SUFFIXES):
            raise DiffRejected(f"expected a {' / '.join(DIFF_SUFFIXES)} file")
        raw = await diff.read(MAX_DIFF_BYTES + 1)
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as e:
            raise DiffRejected("the diff is not UTF-8 text") from e
        index = await run_in_threadpool(repos.index, repo_id)
        return PrReportOut(**await run_in_threadpool(pr_report_for, index, text, depth))

    @app.post("/v1/tasks/{task_id}/feedback", responses={404: {"model": Problem}})
    def give_feedback(
        task: Annotated[dict, Depends(existing_task)], body: FeedbackIn, tasks: TasksDep
    ) -> FeedbackOut:
        """👍 / 👎(可附一句话); 同一个任务再评一次会覆盖。👎 的任务可以导出成回归用例候选。"""
        return FeedbackOut(
            **tasks.feedback.set(task["id"], task["owner"], body.rating, body.comment)
        )

    @app.get("/v1/tasks/{task_id}/feedback", responses={404: {"model": Problem}})
    def read_feedback(
        task: Annotated[dict, Depends(existing_task)], tasks: TasksDep
    ) -> FeedbackOut | None:
        found = tasks.feedback.get(task["id"])
        return FeedbackOut(**found) if found else None

    @app.get("/v1/feedback/export", responses={403: {"model": Problem}})
    def export_feedback(tasks: TasksDep, user: UserDep) -> list[dict]:
        """admin: 所有 👎 的任务, 整理成回归用例候选(expected 为空, 要人补上标准答案才能进评估集)。"""
        if user.role != "admin":
            raise Forbidden("only admins can export feedback")
        out = []
        for fb in tasks.feedback.down():
            task = tasks.get(fb["task_id"])
            out.append(regression_candidate(task, fb, tasks.result_event(task["id"])))
        return out

    @app.get("/v1/tasks")
    def list_tasks(
        tasks: TasksDep,
        user: UserDep,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
    ) -> list[TaskOut]:
        """自己的任务, 新的在前(前端的历史列表以这里为准, 不存在浏览器里)。"""
        owner = None if user is ANONYMOUS else user.owner
        return [TaskOut(**t) for t in tasks.list_for(owner, limit)]

    @app.get("/v1/tasks/{task_id}", responses={404: {"model": Problem}})
    def get_task(task: Annotated[dict, Depends(existing_task)]) -> TaskOut:
        return TaskOut(**task)

    @app.post(
        "/v1/tasks/{task_id}/cancel",
        status_code=202,
        responses={404: {"model": Problem}},
    )
    def cancel_task(
        task: Annotated[dict, Depends(existing_task)], tasks: TasksDep
    ) -> TaskOut:
        """协作式取消: 当前这一步(正在进行的模型调用)做完才停, 用事件流里的 status 确认已经停下。"""
        return TaskOut(**tasks.cancel(task["id"]))

    @app.post("/v1/tasks/{task_id}/stream-token", responses={404: {"model": Problem}})
    def stream_token(task: Annotated[dict, Depends(existing_task)]) -> dict:
        """换一个只对这个任务有效、60 秒过期的 token, 给浏览器的 EventSource / WebSocket 用(它们不能带请求头)。"""
        security: Security | None = app.state.security
        if security is None:
            return {"token": None, "expires_in": None}
        return {
            "token": security.streams.issue(task["id"], task["owner"]),
            "expires_in": security.streams.ttl,
        }

    @app.post(
        "/v1/tasks/{task_id}/decision",
        status_code=202,
        responses={404: {"model": Problem}, 409: {"model": Problem}},
    )
    def decide(
        task: Annotated[dict, Depends(existing_task)],
        body: DecisionBody,
        tasks: TasksDep,
    ) -> TaskOut:
        """对等待批准的工具调用给出决定(approve / edit / reject), 任务在后台继续; 结果仍从事件流里看。"""
        tasks.decide(
            task["id"], [d.model_dump(exclude_none=True) for d in body.decisions]
        )
        return TaskOut(**tasks.get(task["id"]))

    @app.websocket("/v1/tasks/{task_id}/ws")
    async def task_ws(
        websocket: WebSocket,
        task_id: str,
        after: int = 0,
        stream_token: str | None = None,
    ):
        """同一条连接上: 服务端推事件(和 SSE 相同的 id / event / data), 客户端发 cancel / decision / pong。"""
        tasks: TaskService = websocket.app.state.tasks
        security: Security | None = websocket.app.state.security
        try:
            task = await run_in_threadpool(tasks.get, task_id)
            if security is not None:
                if stream_token:
                    owner = security.streams.verify(stream_token, task_id)
                else:
                    token = bearer(websocket.headers)
                    if not token:
                        raise AuthError("missing credentials")
                    owner = security.keys.verify(token).owner
                if owner != task["owner"]:
                    raise TaskNotFound(task_id)
        except AuthError:
            await websocket.close(code=4401, reason="unauthorized")
            return
        except TaskNotFound:
            await websocket.close(code=4404, reason="task not found")
            return
        await websocket.accept()
        send_lock = asyncio.Lock()

        async def send(frame: dict):
            async with send_lock:
                await websocket.send_json(frame)

        async def sender():
            cursor, last_sent = after, time.monotonic()
            while True:
                rows = await run_in_threadpool(tasks.events, task_id, cursor)
                for row in rows:
                    cursor = row["id"]
                    await send(
                        {
                            "id": row["id"],
                            "event": row["type"],
                            "data": {
                                k: v for k, v in row.items() if k not in ("id", "type")
                            },
                        }
                    )
                    last_sent = time.monotonic()
                    if row["type"] == "end":
                        return
                if not rows:
                    if tasks.stopping.is_set():
                        await send({"event": "server_shutdown"})
                        return
                    if time.monotonic() - last_sent > WS_PING_SECONDS:
                        await send({"event": "ping"})
                        last_sent = time.monotonic()
                    await asyncio.sleep(SSE_POLL_SECONDS)

        async def receiver():
            while True:
                try:
                    command = WsCommand.model_validate(await websocket.receive_json())
                except (ValidationError, json.JSONDecodeError) as e:
                    await send(
                        {"event": "command_error", "data": {"detail": str(e)[:300]}}
                    )
                    continue
                try:
                    if command.type == "cancel":
                        status = (await run_in_threadpool(tasks.cancel, task_id))[
                            "status"
                        ]
                        await send(
                            {
                                "event": "ack",
                                "data": {"command": "cancel", "status": status},
                            }
                        )
                    elif command.type == "decision":
                        decisions = [
                            d.model_dump(exclude_none=True)
                            for d in command.decisions or []
                        ]
                        await run_in_threadpool(tasks.decide, task_id, decisions)
                        await send({"event": "ack", "data": {"command": "decision"}})
                except TaskConflict as e:
                    await send({"event": "command_error", "data": {"detail": str(e)}})

        sending = asyncio.create_task(sender())
        receiving = asyncio.create_task(receiver())
        done, pending = await asyncio.wait(
            {sending, receiving}, return_when=asyncio.FIRST_COMPLETED
        )
        for task in pending:
            task.cancel()
        if sending in done:
            await websocket.close(code=1000)
        elif isinstance(receiving.exception(), WebSocketDisconnect):
            log.info("ws client left task %s", task_id)

    @app.get(
        "/v1/tasks/{task_id}/events",
        response_class=EventSourceResponse,
        responses={404: {"model": Problem}},
    )
    async def task_events(
        task: Annotated[dict, Depends(streamable_task)],
        request: Request,
        tasks: TasksDep,
        last_event_id: Annotated[str | None, Header()] = None,
        after: int = 0,
    ):
        """SSE 事件流。断线重连时浏览器会自动带 Last-Event-ID; 也可以用 ?after=<事件 id>。读到 end 事件后结束。"""
        cursor = (
            int(last_event_id) if last_event_id and last_event_id.isdigit() else after
        )
        yield ServerSentEvent(retry=SSE_RETRY_MS, comment="stream start")
        while True:
            rows = await run_in_threadpool(tasks.events, task["id"], cursor)
            for row in rows:
                cursor = row["id"]
                yield ServerSentEvent(
                    id=str(row["id"]),
                    event=row["type"],
                    data={k: v for k, v in row.items() if k not in ("id", "type")},
                )
                if row["type"] == "end":
                    return
            if not rows:
                if await request.is_disconnected():
                    return
                if tasks.stopping.is_set():
                    # the client's EventSource reconnects after `retry` ms, to whichever instance is up
                    yield ServerSentEvent(comment="server shutting down, reconnect")
                    return
                await asyncio.sleep(SSE_POLL_SECONDS)

    return app
