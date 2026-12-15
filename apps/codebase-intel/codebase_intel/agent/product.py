"""
product.py - the product agent: ReAct graph + code-base tools + a system prompt that demands an evidence table

Versions: v1 is the first product; v2_prompt adds a prompt rule (every affected method gets file:line), v2_tool makes
get_impact return definition locations, v2 does both. v2 ships (on a second repository v2_prompt fell to 2/8 on
2-hop questions, v2 stayed 8/8). TOOLSETS remove tools for ablation runs.
"""

import time

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool

from . import code_tools as ct
from .adapters import payload, to_langchain
from .graph import build_react_graph
from .models import chat_model

MAX_MODEL_CALLS = 12
TOOL_OUTPUT_CHARS = 1500

SYSTEM = (
    "你是 httpx 0.29.0 代码库助手, 回答关于 httpx 用法和源码结构的问题。\n"
    "规则:\n"
    "1. 涉及 httpx 的事实(默认值、用法、谁调用谁、影响范围)必须先用工具查, 结论只依据工具结果, 不要凭记忆补充。\n"
    "2. 调用关系要区分 confirmed(静态分析确认)和 inferred(推测); 动态调用(unresolved)要说明无法静态确定。\n"
    "3. 工具查不到(符号不存在、文档里没有)就如实说没有找到, 不要编造。\n"
    "4. 和 httpx 无关的一般性问题直接回答, 不调用工具。\n"
    "5. 用中文回答, 简洁, 先给结论; 代码标识符保持原样。"
)

PRODUCT_SYSTEM = SYSTEM + (
    "\n6. 回答最后附一张证据表, 表头固定为: | 结论 | 证据 | 可信程度 |\n"
    "   - 结论: 一条具体结论; 涉及代码时写出函数 / 方法名(如 `Client.send`)\n"
    "   - 证据: 代码写 文件:行号(用 find_symbol / read_source 返回的 location, 如 httpx/_client.py:123); "
    "文档写出处路径(如 docs/advanced/timeouts.md)\n"
    "   - 可信程度: 确认(工具结果直接支持) / 推测(按方法名或类型推测的调用) / 需要验证(动态调用、证据不足、工具查不到)\n"
    "   没有工具证据的结论不要标成确认。"
)

TOOLSETS = {
    "full": None,
    "no_impact": [
        "search_docs",
        "find_symbol",
        "read_source",
        "get_callers",
        "get_callees",
    ],
    "no_graph": ["search_docs", "find_symbol", "read_source"],
    "docs_only": ["search_docs"],
}

# v2 prompt fix: impact answers used to stop after get_impact and offer to look up the lines later
PRODUCT_SYSTEM_V2 = PRODUCT_SYSTEM + (
    "\n7. 证据表里每个受影响的方法都要写出定义所在的 文件:行号。工具结果里没有位置时, 先用 find_symbol 查到再回答,"
    " 不要留给用户补, 也不要写'如需行号可以再查'。"
)


class ImpactWithLocationsArgs(ct.ImpactArgs):
    pass


def get_impact_with_locations(
    qualname: str, depth: int = 2, include_inferred: bool = False
) -> dict:
    """tool fix: get_impact also returns where each affected method is defined (file:line), so no extra lookups."""
    result = ct.get_impact(qualname, depth=depth, include_inferred=include_inferred)
    graph = ct._graph()
    result["locations"] = {
        q: f"{graph.defs[q].path}:{graph.defs[q].lineno}"
        for names in result["affected_by_hop"].values()
        for q in names
    }
    return result


SYSTEMS = {
    "v1": PRODUCT_SYSTEM,
    "v2_prompt": PRODUCT_SYSTEM_V2,
    "v2_tool": PRODUCT_SYSTEM,
    "v2": PRODUCT_SYSTEM_V2,
}


def product_tools(version: str, toolset: str = "full"):
    tools = to_langchain(TOOLSETS[toolset])
    if version in ("v2_tool", "v2") and any(t.name == "get_impact" for t in tools):
        _, _, description = ct.TOOLS["get_impact"]
        fixed = StructuredTool.from_function(
            func=lambda **kw: payload(get_impact_with_locations(**kw)),
            name="get_impact",
            description=description
            + " 每个受影响方法附带定义位置(locations: 限定名 -> 文件:行号)。",
            args_schema=ImpactWithLocationsArgs,
        )
        tools = [fixed if t.name == "get_impact" else t for t in tools]
    return tools


def build_product(
    model: str, toolset: str = "full", system: str | None = None, version: str = "v2"
):
    llm = chat_model(model, thinking=False)
    return build_react_graph(
        llm,
        product_tools(version, toolset),
        system_prompt=system or SYSTEMS[version],
        max_model_calls=MAX_MODEL_CALLS,
    )


def run_product(graph, question: str) -> dict:
    start = time.perf_counter()
    out = graph.invoke({"messages": [HumanMessage(question)]})
    messages = out["messages"]
    ai = [m for m in messages if isinstance(m, AIMessage)]
    results = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
    steps = []
    for m in ai:
        for c in m.tool_calls:
            r = results.get(c["id"])
            steps.append(
                {
                    "name": c["name"],
                    "args": c["args"],
                    "status": getattr(r, "status", None),
                    "output": str(r.content)[:TOOL_OUTPUT_CHARS] if r else None,
                }
            )
    usage = [m.usage_metadata or {} for m in ai]
    final = ai[-1] if ai else None
    return {
        "answer": final.content if final is not None and not final.tool_calls else "",
        "steps": steps,
        "model_calls": len(ai),
        "prompt_tokens": sum(u.get("input_tokens", 0) for u in usage),
        "completion_tokens": sum(u.get("output_tokens", 0) for u in usage),
        "seconds": round(time.perf_counter() - start, 1),
    }
