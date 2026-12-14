"""
adapters.py - 把 codebase_tools 的业务函数包装成两种"入口"(surface): 第 4 周的 ToolRegistry 和 LangChain 工具

两种包装返回给模型的内容格式相同({"ok": true, "result": ...}, 超过 4000 字符截断), 12a 的对比才公平。
MCP 的包装在 12c 的 codebase_server.py。
"""

import json

from langchain.agents.middleware import ToolErrorMiddleware
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.tools import StructuredTool

from framework.tools import BusinessError, ToolRegistry
from week12_agent_mcp.codebase_tools import TOOLS

MAX_RESULT_CHARS = ToolRegistry().max_result_chars


def payload(result) -> str:
    """Same success payload as ToolRegistry.execute."""
    text = json.dumps(result, ensure_ascii=False)
    if len(text) > MAX_RESULT_CHARS:
        body = {"ok": True, "truncated": True, "result": text[:MAX_RESULT_CHARS]}
    else:
        body = {"ok": True, "result": result}
    return json.dumps(body, ensure_ascii=False)


def to_registry(names=None) -> ToolRegistry:
    registry = ToolRegistry(backoff=0)
    for name in names or TOOLS:
        func, args_model, description = TOOLS[name]
        registry.register(name, description, args_model)(func)
    return registry


def _wrap(func):
    def run(**kwargs):
        return payload(func(**kwargs))

    return run


def to_langchain(names=None, specs: dict | None = None) -> list[StructuredTool]:
    """specs: a TOOLS-shaped dict (week 17's code_tools_for another repo); default the httpx TOOLS."""
    specs = specs or TOOLS
    tools = []
    for name in names or specs:
        func, args_model, description = specs[name]
        tools.append(
            StructuredTool.from_function(
                func=_wrap(func),
                name=name,
                description=description,
                args_schema=args_model,
            )
        )
    return tools


def _business_error(exc, request):
    if isinstance(exc, BusinessError):
        return json.dumps(
            {"ok": False, "error_type": "business_error", "message": str(exc)},
            ensure_ascii=False,
        )
    return None


def business_error_middleware() -> ToolErrorMiddleware:
    """BusinessError -> an error ToolMessage the model can read (same payload as ToolRegistry); anything else propagates."""
    return ToolErrorMiddleware(on_error=_business_error)


class ScriptedModel(GenericFakeChatModel):
    """Replays a fixed list of AIMessages (tool calls included) so agent plumbing can be tested without spending tokens."""

    def bind_tools(self, tools, **kwargs):
        return self
