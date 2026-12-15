"""
mcp.py - 同一个后端再暴露一个 MCP 接口: REST 给自己的前端, MCP 给 Claude Code / Kiro 这类现成的 Agent

设计取舍: 一般用现成的 Agent, 自己做它们没有的部分(内部工具和知识)。所以这里只暴露确定性的代码库工具,
不暴露"让我们的 Agent 回答"——推理交给对方的 Agent, 本服务不花模型额度(search_docs 的重排除外)。

- 工具和 REST / 产品 Agent 用的是同一份函数(repos.tools_for), 每个工具多一个 repo_id 参数; 再加 list_repos / repo_map
- Streamable HTTP, 无状态(stateless_http): 每个请求独立, 不需要 Mcp-Session-Id, 多实例时不用粘性会话
- 鉴权和 REST 共用 KeyStore 与令牌桶: 挂在 /mcp 下的一个 ASGI 中间件检查 Authorization: Bearer
"""

import inspect
import json
from typing import Annotated, Any

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field

from ..runtime.repos import BUILTIN_ID, RepoService, tools_for
from .security import AuthError, RateLimited, Security


def _signature_from_model(args_model) -> inspect.Signature:
    """Parameters carrying the Pydantic field descriptions and constraints, so FastMCP's generated inputSchema
    matches the schema the LangChain tools send."""
    params = []
    for name, field in args_model.model_fields.items():
        annotated = Annotated[field.annotation, field]
        default = inspect.Parameter.empty if field.is_required() else field.default
        params.append(
            inspect.Parameter(
                name,
                inspect.Parameter.KEYWORD_ONLY,
                default=default,
                annotation=annotated,
            )
        )
    return inspect.Signature(params)


READ_ONLY = ToolAnnotations(
    readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False
)
INSTRUCTIONS = (
    "Code intelligence over indexed Python repositories: list them, then search docs, find definitions, read "
    "source and walk the static call graph (callers, callees, change impact) of one repository by repo_id. "
    "Call-graph edges are labelled confirmed / inferred / unresolved; keep that distinction in answers."
)
VERSION = "v2"  # get_impact also returns where each affected method is defined (17b)


def build_mcp(repos: RepoService) -> FastMCP:
    mcp = FastMCP(
        "codebase-intel",
        instructions=INSTRUCTIONS,
        stateless_http=True,
        json_response=True,
        streamable_http_path="/",
    )

    def list_repos() -> list[dict[str, Any]]:
        """列出已经导入的仓库(id、名字、状态、统计)。其他工具的 repo_id 用这里的 id; 只有 status=ready 的能用。"""
        return [
            {k: r[k] for k in ("id", "label", "status", "stats")} for r in repos.list()
        ]

    def repo_map(
        repo_id: Annotated[str, Field(description="list_repos 返回的仓库 id")],
    ) -> list[dict[str, Any]]:
        """仓库地图: 每个模块的路径、类和公开函数, 用来决定先看哪里。"""
        return repos.index(repo_id).repo_map()

    mcp.add_tool(list_repos, annotations=READ_ONLY)
    mcp.add_tool(repo_map, annotations=READ_ONLY)

    template = tools_for(repos.index(BUILTIN_ID), VERSION)
    for tool in template:
        mcp.add_tool(
            _repo_tool(repos, tool.name, tool.args_schema),
            name=tool.name,
            description=tool.description.replace("httpx", "这个仓库")
            + " repo_id: list_repos 返回的仓库 id。",
            annotations=READ_ONLY,
        )
    return mcp


def _repo_tool(repos: RepoService, name: str, args_model):
    """The same LangChain tool the product agent uses, picked per call for the repository in repo_id."""

    def run(repo_id: str, **kwargs):
        index = repos.index(repo_id)
        tool = next(t for t in tools_for(index, VERSION) if t.name == name)
        result = json.loads(tool.invoke(kwargs))
        if isinstance(result, dict) and result.get("ok") is False:
            raise ValueError(
                result.get("message") or result
            )  # FastMCP turns it into an isError result
        return result.get("result", result) if isinstance(result, dict) else result

    params = [
        inspect.Parameter(
            "repo_id",
            inspect.Parameter.KEYWORD_ONLY,
            annotation=Annotated[str, Field(description="list_repos 返回的仓库 id")],
        ),
        *_signature_from_model(args_model).parameters.values(),
    ]
    run.__name__ = name
    run.__signature__ = inspect.Signature(params, return_annotation=Any)
    run.__annotations__ = {p.name: p.annotation for p in params} | {"return": Any}
    return run


class McpAuth:
    """ASGI middleware in front of the MCP app: the same API keys and rate limit as the REST routes."""

    def __init__(self, app, security: Security | None):
        self.app, self.security = app, security

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or self.security is None:
            return await self.app(scope, receive, send)
        headers = {k.decode().lower(): v.decode() for k, v in scope["headers"]}
        auth = headers.get("authorization", "")
        token = auth[7:].strip() if auth.lower().startswith("bearer ") else None
        try:
            if not token:
                raise AuthError("missing API key")
            user = self.security.keys.verify(token)
            (self.security.mcp_limiter or self.security.limiter).check(user.key_id)
        except AuthError as e:
            return await _json(
                send, 401, {"error": str(e)}, {"www-authenticate": "Bearer"}
            )
        except RateLimited as e:
            return await _json(
                send, 429, {"error": str(e)}, {"retry-after": str(e.retry_after)}
            )
        scope.setdefault("state", {})["key_id"] = user.key_id
        return await self.app(scope, receive, send)


async def _json(send, status: int, body: dict, headers: dict):
    data = json.dumps(body).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [(b"content-type", b"application/json")]
            + [(k.encode(), v.encode()) for k, v in headers.items()],
        }
    )
    await send({"type": "http.response.body", "body": data})
