"""
codebase_server.py - 北极星产品的 MCP Server: 把 codebase_tools 的 6 个代码库工具 + 1 个写报告的工具暴露成 MCP

业务函数在 codebase_tools.py, 这里只做 MCP 这一层包装(12a 的 ToolRegistry / LangChain 包装在 adapters.py)。
- tools: 参数和描述从 codebase_tools.TOOLS 里的 Pydantic 模型生成, 和另外两种包装看到的 schema 一样;
  带 tool annotations(readOnlyHint 等), 客户端可以据此决定要不要先问用户
- save_report: 唯一有副作用的工具, 只能写到 devenv_temp/reports/ 下, 12d 用它演示人工审批
- resources: httpx://version、callgraph://stats、source://{qualname}
- prompts: impact_report(qualname) —— 变更影响分析报告的提示词模板

运行:
  python codebase_server.py                         # stdio(给 Kiro CLI / 12d 的 agent 用)
  python codebase_server.py --http 8765             # Streamable HTTP, 有会话(Mcp-Session-Id)
  python codebase_server.py --http 8766 --stateless # Streamable HTTP, 无会话
HTTP 模式只监听 127.0.0.1, 没有认证; 不要改成 0.0.0.0 暴露到网络上。
"""

import argparse
import inspect
import re
from collections import Counter
from pathlib import Path
from typing import Annotated, Any

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field

from week12_agent_mcp import codebase_tools as ct

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "devenv_temp" / "reports"
READ_ONLY = ToolAnnotations(
    readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False
)
INSTRUCTIONS = (
    "Tools for understanding the httpx 0.29.0 code base: search its docs, find definitions, "
    "read source, and walk the static call graph (callers, callees, change impact). "
    "Call-graph edges are labelled confirmed / inferred / unresolved; keep that distinction in answers."
)


def _signature_from_model(args_model) -> inspect.Signature:
    """Build a function signature whose parameters carry the Pydantic field descriptions and constraints,
    so FastMCP's generated inputSchema matches the schema the other two surfaces send."""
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


def _wrap(name, func, args_model):
    def tool_fn(**kwargs):
        return func(**kwargs)

    tool_fn.__name__ = name
    tool_fn.__signature__ = _signature_from_model(args_model).replace(
        return_annotation=inspect.signature(func).return_annotation
    )
    tool_fn.__annotations__ = {
        **{p.name: p.annotation for p in tool_fn.__signature__.parameters.values()},
        "return": tool_fn.__signature__.return_annotation,
    }
    return tool_fn


def save_report(
    title: Annotated[
        str,
        Field(
            description="报告标题, 也用作文件名(只保留字母、数字、-、_)", max_length=80
        ),
    ],
    markdown: Annotated[str, Field(description="报告正文, Markdown", max_length=20000)],
) -> dict[str, Any]:
    """把一份变更影响分析报告保存成 Markdown 文件(会写磁盘, 同名文件会被覆盖)。"""
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", title).strip("-")[:60] or "report"
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORT_DIR / f"{slug}.md"
    path.write_text(f"# {title}\n\n{markdown}\n", encoding="utf-8")
    return {"saved": str(path.relative_to(ROOT)), "chars": len(markdown)}


def build_server(**settings) -> FastMCP:
    mcp = FastMCP("httpx-codebase", instructions=INSTRUCTIONS, **settings)
    for name, (func, args_model, description) in ct.TOOLS.items():
        mcp.add_tool(
            _wrap(name, func, args_model),
            name=name,
            description=description,
            annotations=READ_ONLY,
        )
    mcp.add_tool(
        save_report,
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=True,
            idempotentHint=True,
            openWorldHint=False,
        ),
    )

    @mcp.resource("httpx://version", mime_type="text/plain")
    def version() -> str:
        """Which httpx release this server indexes."""
        return "httpx 0.29.0"

    @mcp.resource("callgraph://stats", mime_type="application/json")
    def stats() -> dict:
        """Size of the call graph and how many edges carry each label."""
        graph = ct._graph()
        return {
            "definitions": len(graph.defs),
            "classes": len(graph.classes),
            "edges_by_label": dict(Counter(e.label for e in graph.edges)),
        }

    @mcp.resource("source://{qualname}", mime_type="text/x-python")
    def source(qualname: str) -> str:
        """Source code of one function or method, with line numbers."""
        return ct.read_source(qualname)["source"]

    @mcp.prompt()
    def impact_report(qualname: str) -> str:
        """变更影响分析报告: 改动某个函数前, 列出影响范围、证据和可信程度。"""
        return (
            f"我准备修改 httpx 的 {qualname}。请做一份变更影响分析:\n"
            "1. 用 find_symbol 确认完整限定名, 用 read_source 看它做什么\n"
            "2. 用 get_impact(depth=2) 列出确认的影响范围, 再用 include_inferred=true 列出推测的部分, 两者分开写\n"
            "3. 用 get_callees 找出 unresolved 的动态调用, 说明静态分析覆盖不到的风险\n"
            "4. 需要时用 search_docs 查文档里对这个行为的说明\n"
            "每条结论附上证据(函数名、文件:行号或文档出处)和可信程度(确认 / 推测 / 需要验证)。"
        )

    return mcp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--http",
        type=int,
        metavar="PORT",
        help="serve Streamable HTTP on 127.0.0.1:PORT",
    )
    parser.add_argument(
        "--stateless",
        action="store_true",
        help="no Mcp-Session-Id, every request stands alone",
    )
    args = parser.parse_args()
    if args.http:
        build_server(
            host="127.0.0.1", port=args.http, stateless_http=args.stateless
        ).run("streamable-http")
    else:
        build_server().run("stdio")


if __name__ == "__main__":
    main()
