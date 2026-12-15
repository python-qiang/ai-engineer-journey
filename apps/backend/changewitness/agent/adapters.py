"""
adapters.py - wraps the code_tools business functions as LangChain tools

Every tool returns the same payload shape to the model: {"ok": true, "result": ...}, cut at 4000 characters.
The MCP surface (api/mcp.py) wraps the same functions.
"""

import json

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.tools import StructuredTool

from .code_tools import TOOLS

MAX_RESULT_CHARS = 4000


def payload(result) -> str:
    text = json.dumps(result, ensure_ascii=False)
    if len(text) > MAX_RESULT_CHARS:
        body = {"ok": True, "truncated": True, "result": text[:MAX_RESULT_CHARS]}
    else:
        body = {"ok": True, "result": result}
    return json.dumps(body, ensure_ascii=False)


def _wrap(func):
    def run(**kwargs):
        return payload(func(**kwargs))

    return run


def to_langchain(names=None, specs: dict | None = None) -> list[StructuredTool]:
    """specs: a TOOLS-shaped dict (code_tools_for another repo); default the httpx TOOLS."""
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


class ScriptedModel(GenericFakeChatModel):
    """Replays a fixed list of AIMessages (tool calls included) so agent plumbing can be tested without spending tokens."""

    def bind_tools(self, tools, **kwargs):
        return self
