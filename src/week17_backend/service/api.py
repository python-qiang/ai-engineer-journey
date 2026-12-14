"""
api.py - HTTP 适配层: 把 core.py 的 ProductService 接到 FastAPI 上

- 请求 / 响应都是 Pydantic 模型, Swagger(/docs)从它们生成
- 错误统一用 RFC 9457 problem details(`application/problem+json`: type / title / status / detail), 都带 request_id;
  500 不把异常内容返回给客户端(可能含路径、key 片段), 只写进服务端日志
- ProductService 放在 app.state 上, 路由通过依赖注入拿; 测试可以换掉 app.state.service 或用 dependency_overrides
- /v1/ask 是 `def` 路由: Agent 是同步代码, FastAPI 会把 def 路由放进线程池执行, 不堵事件循环(17a 实验)
"""

import logging
import uuid
from typing import Annotated

from fastapi import Depends, FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from .core import Answer, ModelUnavailable, ProductService
from .repos import RepoNotFound, RepoNotReady, RepoRejected, RepoService, RepoSpec

log = logging.getLogger("service")

RETRY_AFTER_SECONDS = 30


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


def get_service(request: Request) -> ProductService:
    return request.app.state.service


def get_repos(request: Request) -> RepoService:
    return request.app.state.repos


ServiceDep = Annotated[ProductService, Depends(get_service)]
ReposDep = Annotated[RepoService, Depends(get_repos)]


def create_app(service: ProductService, repos: RepoService | None = None) -> FastAPI:
    app = FastAPI(
        title="Codebase Intelligence API",
        version="0.1.0",
        description="AI 代码库理解与变更影响分析(北极星产品后端)",
    )
    app.state.service = service
    app.state.repos = repos

    @app.middleware("http")
    async def request_id(request: Request, call_next):
        request.state.request_id = (
            request.headers.get("x-request-id") or uuid.uuid4().hex
        )
        response = await call_next(request)
        response.headers["x-request-id"] = request.state.request_id
        return response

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

    @app.exception_handler(RepoNotReady)
    async def repo_not_ready(request: Request, exc: RepoNotReady):
        return problem(
            request,
            409,
            "repo-not-ready",
            "Repository not ready",
            f"{exc}; poll GET /v1/repos/{{id}} until status is ready",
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
        return {"status": "ok"}

    @app.post(
        "/v1/ask",
        responses={
            422: {"model": Problem},
            503: {"model": Problem},
            500: {"model": Problem},
        },
    )
    def ask(body: AskRequest, service: ServiceDep) -> Answer:
        """同步问答: 一次请求跑完整个 Agent(十几秒到一两分钟)。长任务用 17c 的任务接口。"""
        return service.ask(body.question)

    if repos is None:
        return app

    @app.post("/v1/repos", status_code=202, responses={422: {"model": Problem}})
    def submit_repo(spec: RepoSpec, repos: ReposDep, response: Response) -> RepoOut:
        """提交一个仓库; 校验通过后在后台索引, 立刻返回 202。同一来源重复提交返回同一个 id, 不重复索引。"""
        repo = repos.submit(spec)
        response.headers["Location"] = f"/v1/repos/{repo['id']}"
        return RepoOut(**{k: repo[k] for k in RepoOut.model_fields})

    @app.get("/v1/repos")
    def list_repos(repos: ReposDep) -> list[RepoOut]:
        return [
            RepoOut(**{k: r[k] for k in RepoOut.model_fields}) for r in repos.list()
        ]

    @app.get("/v1/repos/{repo_id}", responses={404: {"model": Problem}})
    def get_repo(repo_id: str, repos: ReposDep) -> RepoOut:
        repo = repos.get(repo_id)
        return RepoOut(**{k: repo[k] for k in RepoOut.model_fields})

    @app.get(
        "/v1/repos/{repo_id}/map",
        responses={404: {"model": Problem}, 409: {"model": Problem}},
    )
    def repo_map(repo_id: str, repos: ReposDep) -> list[dict]:
        """仓库地图: 每个模块的公开函数和类(确定性生成, 给前端做导航)。"""
        return repos.index(repo_id).repo_map()

    @app.post(
        "/v1/repos/{repo_id}/ask",
        responses={
            404: {"model": Problem},
            409: {"model": Problem},
            503: {"model": Problem},
        },
    )
    def ask_repo(repo_id: str, body: RepoAsk, repos: ReposDep) -> Answer:
        return repos.ask(repo_id, body.question)

    return app
