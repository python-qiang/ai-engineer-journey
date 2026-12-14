"""
product.py - 被评估的系统: 北极星产品 v1(第 13 周的 ReAct 图 + 第 12 周的代码库工具 + 带证据表的 system prompt)

TOOLSETS 是 16g 对比第 5 项(结构化代码关系检索有没有用)的几种配置; 16a 只跑 full。
每次运行存下完整的工具调用(参数和截断后的结果), 16e 的轨迹评估直接用。
"""

import importlib
import time

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from framework.lc import chat_model
from week12_agent_mcp import codebase_tools as ct
from week12_agent_mcp.adapters import to_langchain
from week13_langgraph.react_graph import DOCS_RERANKER, build_react_graph

w12a = importlib.import_module("week12_agent_mcp.12a_create_agent")
ct.DOCS_RERANKER = DOCS_RERANKER

MAX_MODEL_CALLS = 12  # the same budget as 13e-13g's single agent
TOOL_OUTPUT_CHARS = 1500

PRODUCT_SYSTEM = w12a.SYSTEM + (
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


def build_product(model: str, toolset: str = "full", system: str = PRODUCT_SYSTEM):
    llm = chat_model(model, thinking=False)
    return build_react_graph(
        llm,
        to_langchain(TOOLSETS[toolset]),
        system_prompt=system,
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
