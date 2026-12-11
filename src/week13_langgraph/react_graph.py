"""
react_graph.py - 第 4 周 run_agent 的 while 循环, 用 LangGraph StateGraph 手写一遍(13a), 后面几个任务复用

    START -> model --(有 tool_calls)--> tools --(没到上限)--> model
                  \\--(没有 tool_calls)--> END     \\--(到上限)--> finalize -> END

和 run_agent 一一对应: 每次模型调用算一步; 到上限时最后一轮的工具照样执行, 再让模型不带工具总结一次(finalize=True)。
工具错误按第 4 周的分类转成模型能读的 ToolMessage: unknown_tool / invalid_arguments / business_error;
其他异常照样抛出(和 create_agent 的默认行为一样, 见 12a Part B)。
"""

import json
import time
from typing import Annotated, Literal

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables.config import ContextThreadPoolExecutor
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, RetryPolicy, interrupt
from pydantic import ValidationError
from typing_extensions import TypedDict

from framework.agent import FINALIZE_PROMPT
from framework.lc import is_transient_model_error
from framework.tools import BusinessError

# chosen in 00_docs_reranker.py; 13f: doubao's free quota ran out, cached rankings are reused and new queries go to
# SCNet-Max (as good on the 10a eval set, see week13 notes §0)
DOCS_RERANKER = ["ark/doubao-seed-2.1-lite", "scnet/SCNet-Max"]
# 13e: SCNet refused connections for a few minutes; 13f: SCNet 429 request-rate limits with parallel agents.
# Only transient errors are retried (13b: the default retry_on also retries 4xx and business errors)
MODEL_RETRY = RetryPolicy(
    max_attempts=5, initial_interval=10, retry_on=is_transient_model_error
)


class AgentState(TypedDict):
    # add_messages is the reducer: a node returns only its new messages and they are appended (or replaced by id)
    messages: Annotated[list[AnyMessage], add_messages]
    # no reducer: the value a node returns overwrites the old one
    model_calls: int


def _error(call, error_type, message, **extra) -> ToolMessage:
    body = {"ok": False, "error_type": error_type, "message": message, **extra}
    return ToolMessage(
        json.dumps(body, ensure_ascii=False),
        tool_call_id=call["id"],
        name=call["name"],
        status="error",
    )


def run_tool(tools_by_name: dict, call: dict) -> ToolMessage:
    tool = tools_by_name.get(call["name"])
    if tool is None:
        return _error(
            call,
            "unknown_tool",
            f"no tool named {call['name']!r}; available: {list(tools_by_name)}",
        )
    try:
        content = tool.invoke(call["args"])
    except ValidationError as e:
        return _error(
            call,
            "invalid_arguments",
            "arguments failed validation, fix them and call again",
            errors=[
                {"field": ".".join(map(str, x["loc"])), "problem": x["msg"]}
                for x in e.errors()
            ],
        )
    except BusinessError as e:
        return _error(call, "business_error", str(e))
    return ToolMessage(content, tool_call_id=call["id"], name=call["name"])


def build_react_graph(
    llm,
    tools,
    *,
    system_prompt: str,
    max_model_calls: int = 8,
    finalize: bool = True,
    checkpointer=None,
    approve_tools: frozenset[str] = frozenset(),
):
    """approve_tools: tool names that need a human decision (13c). A `review` node between model and tools
    calls interrupt() with those calls; resume with Command(resume=[decision, ...]) in the same order:
    {"type": "approve"} / {"type": "edit", "args": {...}} / {"type": "reject", "message": "..."}.
    Needs a checkpointer."""
    tools_by_name = {t.name: t for t in tools}
    bound = llm.bind_tools(tools)

    def model(state: AgentState):
        reply = bound.invoke([SystemMessage(system_prompt), *state["messages"]])
        return {"messages": [reply], "model_calls": state.get("model_calls", 0) + 1}

    def review(state: AgentState) -> Command[Literal["tools"]]:
        ai = state["messages"][-1]
        gated = [c for c in ai.tool_calls if c["name"] in approve_tools]
        if not gated:
            return Command(goto="tools")
        # nothing with side effects before interrupt(): on resume the node runs again from the top
        decisions = interrupt(
            {
                "action_requests": [
                    {"id": c["id"], "name": c["name"], "args": c["args"]} for c in gated
                ]
            }
        )
        by_id = {c["id"]: d for c, d in zip(gated, decisions, strict=True)}
        calls, rejected = [], []
        for c in ai.tool_calls:
            d = by_id.get(c["id"], {"type": "approve"})
            if d["type"] == "edit":
                c = {**c, "args": d["args"]}
            if d["type"] == "reject":
                rejected.append(
                    _error(c, "rejected_by_reviewer", d.get("message", "rejected"))
                )
            calls.append(c)
        # same id -> add_messages replaces the AI message, so the history shows the edited arguments
        edited = AIMessage(
            content=ai.content,
            tool_calls=calls,
            id=ai.id,
            usage_metadata=ai.usage_metadata,
            response_metadata=ai.response_metadata,
        )
        return Command(goto="tools", update={"messages": [edited, *rejected]})

    def run_tools(state: AgentState):
        last_ai = max(
            i for i, m in enumerate(state["messages"]) if isinstance(m, AIMessage)
        )
        answered = {
            m.tool_call_id
            for m in state["messages"][last_ai:]
            if isinstance(m, ToolMessage)
        }
        calls = [
            c for c in state["messages"][last_ai].tool_calls if c["id"] not in answered
        ]
        # a plain ThreadPoolExecutor drops contextvars: get_stream_writer() and callbacks fail inside the tool (13a Part D)
        with ContextThreadPoolExecutor(max_workers=max(len(calls), 1)) as pool:
            results = list(pool.map(lambda c: run_tool(tools_by_name, c), calls))
        return {"messages": results}

    def finalize_node(state: AgentState):
        prompt = HumanMessage(FINALIZE_PROMPT)
        reply = llm.invoke([SystemMessage(system_prompt), *state["messages"], prompt])
        return {
            "messages": [prompt, reply],
            "model_calls": state["model_calls"] + 1,
        }

    def after_model(state: AgentState) -> Literal["review", "tools", "__end__"]:
        if not state["messages"][-1].tool_calls:
            return END
        return "review" if approve_tools else "tools"

    def after_tools(state: AgentState) -> Literal["model", "finalize", "__end__"]:
        if state["model_calls"] < max_model_calls:
            return "model"
        return "finalize" if finalize else END

    builder = StateGraph(AgentState)
    builder.add_node("model", model, retry_policy=MODEL_RETRY)
    builder.add_node("tools", run_tools)
    if approve_tools:
        builder.add_node("review", review)
    builder.add_node("finalize", finalize_node, retry_policy=MODEL_RETRY)
    builder.add_edge(START, "model")
    builder.add_conditional_edges(
        "model", after_model, ["review" if approve_tools else "tools", END]
    )
    builder.add_conditional_edges("tools", after_tools)
    builder.add_edge("finalize", END)
    return builder.compile(checkpointer=checkpointer)


def summarize(messages: list, seconds: float) -> dict:
    """The same record fields as 12a's run_create_agent, so week 12 and week 13 runs can sit in one table."""
    ai = [m for m in messages if isinstance(m, AIMessage)]
    usage = [m.usage_metadata or {} for m in ai]
    final = ai[-1] if ai else None
    finished = final is not None and not final.tool_calls
    limited = any(
        isinstance(m, HumanMessage) and m.content == FINALIZE_PROMPT for m in messages
    )
    return {
        "answer": final.content if finished else "",
        "stop_reason": "finalize" if limited else ("final" if finished else "limit"),
        "model_calls": len(ai),
        "tool_calls": [c["name"] for m in ai for c in m.tool_calls],
        "tool_errors": sum(
            1 for m in messages if isinstance(m, ToolMessage) and m.status == "error"
        ),
        "prompt_tokens": sum(u.get("input_tokens", 0) for u in usage),
        "completion_tokens": sum(u.get("output_tokens", 0) for u in usage),
        "reasoning_tokens": sum(
            (u.get("output_token_details") or {}).get("reasoning", 0) for u in usage
        ),
        "seconds": round(seconds, 1),
    }


def run_graph(graph, question: str, config=None, verbose=False) -> dict:
    start = time.perf_counter()
    messages = []
    for update in graph.stream(
        {"messages": [HumanMessage(question)]}, config, stream_mode="updates"
    ):
        for node, data in update.items():
            for m in (data or {}).get("messages", []):
                messages.append(m)
                if verbose:
                    calls = [
                        f"{c['name']}({c['args']})"
                        for c in getattr(m, "tool_calls", [])
                    ]
                    print(
                        f"  [{node}] {type(m).__name__} {calls or str(m.content)[:80]!r}"
                    )
    return summarize(messages, time.perf_counter() - start)
