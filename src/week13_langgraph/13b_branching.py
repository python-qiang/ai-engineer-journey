"""
第13周 - 任务 b: 分支与并行 —— 路由函数 vs Command、Send 扇出、节点级重试 / 超时 / 缓存, Router 工作流 vs Agent

基于 13a 的 react_graph.py 扩展, 题目和判分沿用第 12 周 12a。
第 9 周 05a 比过 "LCEL 写死的流程 vs Agent": 流程内省 token, 流程外的问题答不了(0/2)。
这里用状态图把两者接起来: 能识别的问题走固定流程, 识别不了的交给 Agent 兜底(LangGraph 说的"受控的自主")。

=== 本任务完成后你需要掌握的 ===

1. 两种路由写法:
   - 条件边: add_conditional_edges(源节点, 路由函数), 路由函数只读 State、返回节点名; 节点和路由分开
   - Command: 节点自己返回 Command(goto="下一个节点", update={...}), 更新状态和决定去向一步完成;
     要在节点的返回类型上写 Command[Literal[...]], 画图时才知道它能去哪
2. Send: 运行时才知道要分几路时(问题拆成几个子查询), 路由函数返回 [Send("节点", 子任务输入), ...],
   每一路只拿到自己那份输入, 结果通过 reducer 合并回主 State(map-reduce)
3. 节点级策略(add_node 的参数):
   - RetryPolicy: 节点抛异常时整个节点重跑; 默认 retry_on 对 ValueError / RuntimeError / OSError 等不重试,
     **对其他自定义异常都重试**(包括"业务失败"), 要自己写 retry_on
   - TimeoutPolicy: 靠 asyncio 取消实现, 同步节点里的 time.sleep 不会被打断
   - CachePolicy + compile(cache=...): 同样的输入直接返回上次的结果
   - 重试的单位是节点: 一个节点里先调模型再调工具, 工具失败时模型也会被重新调用 —— 贵的和会失败的步骤要拆成不同节点
4. 重试用完之后怎么办: 在节点里捕获异常写进 State, 用条件边转到降级节点; 不要让异常直接终止整个图
5. Workflow(工作流: 流程由代码决定)vs Agent(模型决定下一步): 路由 + 固定流程 + Agent 兜底, 比较正确率、token、延迟和路由错误

=== 本任务不需要关心的 ===

- checkpointer 和中断 -> 13c
- 子图的输入输出接口 -> 13e(这里 Agent 兜底是在节点函数里直接 invoke 13a 的图)
- 多个 Agent 之间的分工 -> 13f

=== 练习 ===

Part A 同一个路由用条件边和 Command 各写一遍, 比较图结构(不花 token)
Part B Send: 3 个子查询并行(每个耗时 1 秒) vs 串行; 每一路拿到的输入是什么(不花 token)
Part C 节点策略(不花 token): 临时故障重试后成功 / BusinessError 在默认 retry_on 下被重试 / 自定义 retry_on /
       重试用完转降级节点 / TimeoutPolicy 对 async 和 sync 节点 / CachePolicy
Part D Router 工作流 vs 13a 的 Agent: 12 道题, SCNet-Max 和方舟 glm-5.4(都关思考);
       记录正确率、路由是否符合预期、token、模型调用次数、延迟; Agent 的数字直接用 13a 的记录

Part E 分类错了之后: E1 强制把 t03、t07 分到固定流程(它们本该交给 Agent), 有 / 没有"升级到 Agent"; E2 分类器的稳定性,
       每题分类 5 次, 默认温度和 temperature=0

运行: python 13b_branching.py offline   (Part A-C)
      python 13b_branching.py pilot     (Part D, 每个模型只跑 t01 和 t07)
      python 13b_branching.py full      (Part D 全部)
      python 13b_branching.py misroute  (Part E)
结果追加到 devenv_temp/test_results/week13/13b_branching.md; Part D / E 的运行记录存在 13b_runs.json

=== 实际完成情况(2026-12-10) ===

- 条件边的路由函数是 lambda 时, 画出来的图只有 classify -> END(LangGraph 看不出能去哪), 要传 path_map;
  Command 同理, 要写 Command[Literal[...]] 返回类型
- Send 3 路并行 1.0 s vs 串行 3.0 s, 每一路只收到 {"query"}
- 默认 RetryPolicy 把 BusinessError 重试了 3 次; TimeoutPolicy 挂在同步节点上 compile() 直接报错(只支持 async 节点)
- Router 工作流(分类 + 固定流程 + 其他交给 Agent): 两个模型各 11/12, prompt token 比 Agent 少 45-68%;
  错的那题都是分类把"要同时查文档和源码"的题分进了固定流程, 回答如实说"无法确定"。
  加"结果不够就输出 INSUFFICIENT、转给 Agent"后 12/12, 强制分错的 4 次全被救回; 代价是资料里本来就没有答案的题也会被升级(12 题里 1-2 次)
- 分类器 5 次重复: SCNet-Max 默认温度在 t07 上 1/5 次分错, temperature=0 时 0/5; glm-5.4 都稳定
- 原计划的"按查询 / 创建 / 删除分流"换成了按问题类型分流, 用的是同一套代码库工具。详见 docs/notes.md §2

=== 提示 ===

- 分类用 with_structured_output(method="function_calling"): SCNet-Max 收下 json_schema 但不执行(第 12 周 §9)
- Router 里的工具是代码直接调用的, 也记进 tool_calls, 12a 的"必须调用过工具"判分照样适用
"""

import asyncio
import importlib
import json
import operator
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.cache.memory import InMemoryCache
from langgraph.graph import END, START, StateGraph
from langgraph.types import CachePolicy, Command, RetryPolicy, Send, TimeoutPolicy
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from framework.free_models import ensure_quota
from framework.lc import chat_model
from framework.tools import BusinessError, TransientError
from week12_agent_mcp import codebase_tools as ct
from week12_agent_mcp.adapters import to_langchain
from week13_langgraph.react_graph import (
    DOCS_RERANKER,
    build_react_graph,
    summarize,
)

w12a = importlib.import_module("week12_agent_mcp.12a_create_agent")
w13a = importlib.import_module("week13_langgraph.13a_state_graph")
ct.DOCS_RERANKER = DOCS_RERANKER

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week13"
STORE_PATH = RESULTS_DIR / "13b_runs.json"
REPORT_PATH = RESULTS_DIR / "13b_branching.md"
MODELS = ["scnet/SCNet-Max", "ark/glm-5.4"]
EST_TOKENS_PER_RUN = 6_000


# ---------- Part A: conditional edge vs Command ----------
class Ticket(TypedDict):
    text: str
    route: str
    answer: str


def _classify(text: str) -> str:
    return "docs" if "怎么" in text else "code"


def graph_with_edge(path_map=None):
    g = StateGraph(Ticket)
    g.add_node("classify", lambda s: {"route": _classify(s["text"])})
    g.add_node("docs", lambda s: {"answer": "from docs"})
    g.add_node("code", lambda s: {"answer": "from code"})
    g.add_edge(START, "classify")
    g.add_conditional_edges("classify", lambda s: s["route"], path_map)
    g.add_edge("docs", END)
    g.add_edge("code", END)
    return g.compile()


def graph_with_command(annotated: bool):
    def classify(s) -> Command[Literal["docs", "code"]]:
        route = _classify(s["text"])
        return Command(goto=route, update={"route": route})

    def classify_plain(s):
        route = _classify(s["text"])
        return Command(goto=route, update={"route": route})

    g = StateGraph(Ticket)
    g.add_node("classify", classify if annotated else classify_plain)
    g.add_node("docs", lambda s: {"answer": "from docs"})
    g.add_node("code", lambda s: {"answer": "from code"})
    g.add_edge(START, "classify")
    g.add_edge("docs", END)
    g.add_edge("code", END)
    return g.compile()


def _edges(graph):
    return sorted(
        (e.source, e.target, "conditional" if e.conditional else "fixed")
        for e in graph.get_graph().edges
    )


def part_a(lines):
    lines += ["## Part A: conditional edge vs Command", ""]
    for name, graph in [
        ("conditional edge, lambda router", graph_with_edge()),
        ("conditional edge + path_map", graph_with_edge(["docs", "code"])),
        ("Command[Literal[...]]", graph_with_command(True)),
        ("Command, no annotation", graph_with_command(False)),
    ]:
        out = graph.invoke({"text": "超时怎么设置"})
        lines.append(
            f"- {name}: answer={out['answer']!r}, route={out['route']!r}, edges={_edges(graph)}"
        )
    lines.append("")


# ---------- Part B: Send ----------
class Research(TypedDict):
    question: str
    sub_queries: list[str]
    findings: Annotated[list[str], operator.add]


class Lookup(TypedDict):
    query: str


def part_b(lines):
    lines += ["## Part B: Send (map-reduce)", ""]
    seen_inputs = []

    def plan(s):
        return {"sub_queries": [f"{s['question']} / part {i}" for i in range(1, 4)]}

    def lookup(s: Lookup):
        seen_inputs.append(sorted(s))
        time.sleep(1)
        return {"findings": [f"result for {s['query']}"]}

    def fan_out(s):
        return [Send("lookup", {"query": q}) for q in s["sub_queries"]]

    def lookup_all_sequential(s):
        found = []
        for q in s["sub_queries"]:
            time.sleep(1)
            found.append(f"result for {q}")
        return {"findings": found}

    parallel = StateGraph(Research)
    parallel.add_node("plan", plan)
    parallel.add_node("lookup", lookup)
    parallel.add_edge(START, "plan")
    parallel.add_conditional_edges("plan", fan_out, ["lookup"])
    parallel.add_edge("lookup", END)

    sequential = StateGraph(Research)
    sequential.add_node("plan", plan)
    sequential.add_node("lookup_all", lookup_all_sequential)
    sequential.add_edge(START, "plan")
    sequential.add_edge("plan", "lookup_all")
    sequential.add_edge("lookup_all", END)

    for name, builder in [("Send x3", parallel), ("one node, loop", sequential)]:
        start = time.perf_counter()
        out = builder.compile().invoke({"question": "q", "findings": []})
        lines.append(
            f"- {name}: {time.perf_counter() - start:.2f}s, findings={out['findings']}"
        )
    lines.append(
        f"- keys each Send branch received: {seen_inputs[0]} (not the whole Research state)"
    )
    lines.append("")


# ---------- Part C: node policies ----------
class Box(TypedDict):
    attempts: Annotated[int, operator.add]
    result: str
    error: str


def _one_node_graph(fn, **node_kwargs):
    g = StateGraph(Box)
    g.add_node("work", fn, **node_kwargs)
    g.add_edge(START, "work")
    g.add_edge("work", END)
    return g


def part_c(lines):
    lines += ["## Part C: node policies", ""]
    fast = {"initial_interval": 0.01, "jitter": False}
    calls = {"n": 0}

    def flaky(s):
        calls["n"] += 1
        if calls["n"] < 3:
            raise TransientError("upstream timed out")
        return {"result": f"ok after {calls['n']} attempts"}

    out = (
        _one_node_graph(flaky, retry_policy=RetryPolicy(max_attempts=3, **fast))
        .compile()
        .invoke({"attempts": 0})
    )
    lines.append(
        f"- C1 TransientError twice, RetryPolicy(max_attempts=3): {out['result']}"
    )

    for label, policy in [
        ("default retry_on", RetryPolicy(max_attempts=3, **fast)),
        (
            "retry_on=TransientError",
            RetryPolicy(max_attempts=3, retry_on=TransientError, **fast),
        ),
    ]:
        calls["n"] = 0

        def unknown_symbol(s):
            calls["n"] += 1
            raise BusinessError("unknown qualname 'httpx.Client.fetch'")

        try:
            _one_node_graph(unknown_symbol, retry_policy=policy).compile().invoke(
                {"attempts": 0}
            )
        except BusinessError:
            pass
        lines.append(f"- C2 BusinessError with {label}: node ran {calls['n']} times")

    def always_down(s):
        raise TransientError("still down")

    def guarded(s):
        try:
            return always_down(s)
        except TransientError as e:
            return {"error": str(e)}

    g = StateGraph(Box)
    g.add_node("work", guarded)
    g.add_node("fallback", lambda s: {"result": f"degraded answer ({s['error']})"})
    g.add_edge(START, "work")
    g.add_conditional_edges("work", lambda s: "fallback" if s.get("error") else END)
    g.add_edge("fallback", END)
    out = g.compile().invoke({"attempts": 0})
    lines.append(
        f"- C3 catch in node -> conditional edge -> fallback: {out['result']!r}"
    )

    async def slow_async(s):
        await asyncio.sleep(3)
        return {"result": "finished"}

    def slow_sync(s):
        time.sleep(3)
        return {"result": "finished"}

    for label, fn in [
        ("async node, asyncio.sleep(3)", slow_async),
        ("sync node, time.sleep(3)", slow_sync),
    ]:
        try:
            graph = _one_node_graph(fn, timeout=TimeoutPolicy(run_timeout=1)).compile()
        except ValueError as e:
            lines.append(
                f"- C4 TimeoutPolicy(run_timeout=1), {label}: compile() refused: {str(e)[:120]}"
            )
            continue
        start = time.perf_counter()
        try:
            out = asyncio.run(graph.ainvoke({"attempts": 0}))
            outcome = f"no timeout, result={out.get('result')!r}"
        except Exception as e:  # noqa: BLE001 - record whatever the framework raises
            outcome = f"{type(e).__name__}"
        lines.append(
            f"- C4 TimeoutPolicy(run_timeout=1), {label}: {outcome} after {time.perf_counter() - start:.1f}s"
        )

    calls["n"] = 0

    def expensive(s):
        calls["n"] += 1
        return {"result": f"computed {calls['n']}", "attempts": 1}

    graph = _one_node_graph(expensive, cache_policy=CachePolicy(ttl=60)).compile(
        cache=InMemoryCache()
    )
    results = [graph.invoke({"attempts": 0})["result"] for _ in range(2)]
    results.append(graph.invoke({"attempts": 5})["result"])
    lines.append(
        f"- C5 CachePolicy: results={results}, node ran {calls['n']} times (third call has a different input)"
    )
    lines.append("")


# ---------- Part D: router workflow vs agent ----------
ROUTER_SYSTEM = (
    "你是 httpx 0.29.0 代码库助手的分诊员, 判断用户问题该走哪条处理流程, 不回答问题本身。\n"
    "- callers: 问某个函数 / 方法被谁调用、定义在哪\n"
    "- impact: 问修改某个函数 / 类会影响哪些代码\n"
    "- docs: 问用法、参数默认值、功能有没有、怎么配置(查文档)\n"
    "- general: 和 httpx 代码库无关的一般性问题\n"
    "- other: 以上都不是, 或需要同时查文档和源码、需要读源码细节的问题"
)
EXPECTED_ROUTE = {
    "t01": "callers",
    "t02": "impact",
    "t03": "other",
    "t04": "callers",
    "t05": "docs",
    "t06": "docs",
    "t07": "other",
    "t08": "impact",
    "t09": "general",
    "t10": "callers",
    "t11": "docs",
    "t12": "callers",
}


class Route(BaseModel):
    kind: Literal["callers", "impact", "docs", "general", "other"]
    symbol: str | None = Field(
        None,
        description="callers / impact: 问题里的函数、方法或类名, 原样写, 如 Client.send、Timeout.__init__",
    )
    search_query: str | None = Field(None, description="docs: 用英文写的文档检索查询")


class RouterState(TypedDict):
    question: str
    route: dict
    evidence: list[dict]
    tool_calls: Annotated[list[str], operator.add]
    messages: Annotated[list, operator.add]
    escalated: bool


def _pick(symbol: str, matches: list[dict]) -> str | None:
    """Exact suffix match first (Client.send -> httpx._client.Client.send), then the first callable match."""
    callables = [m for m in matches if m["kind"] != "class"]
    for m in callables:
        if m["qualname"].endswith("." + symbol):
            return m["qualname"]
    return callables[0]["qualname"] if callables else None


INSUFFICIENT = "INSUFFICIENT"
ESCALATE_RULE = f"\n\n如果上面的结果不足以回答问题的任何一部分, 不要部分回答, 只输出 {INSUFFICIENT} 这一个词。"


def build_router(llm, escalate=False, forced_route: Route | None = None):
    """forced_route skips the classifier (Part E: what happens after a misroute)."""
    classifier = llm.with_structured_output(Route, method="function_calling")
    agent = build_react_graph(
        llm,
        to_langchain(),
        system_prompt=w12a.SYSTEM,
        max_model_calls=w12a.MAX_MODEL_CALLS,
    )

    def classify(
        s,
    ) -> Command[Literal["code_lookup", "docs_lookup", "answer", "agent"]]:
        route = forced_route or classifier.invoke(
            [SystemMessage(ROUTER_SYSTEM), HumanMessage(s["question"])]
        )
        goto = {
            "callers": "code_lookup",
            "impact": "code_lookup",
            "docs": "docs_lookup",
            "general": "answer",
            "other": "agent",
        }[route.kind]
        if route.kind in ("callers", "impact") and not route.symbol:
            goto = "agent"
        return Command(goto=goto, update={"route": route.model_dump()})

    def code_lookup(s):
        route, tools = s["route"], ["find_symbol"]
        matches = ct.find_symbol(route["symbol"].split(".")[-1])
        qualname = _pick(route["symbol"], matches)
        evidence = [{"find_symbol": route["symbol"], "result": matches[:8]}]
        if qualname:
            if route["kind"] == "callers":
                evidence.append(
                    {"get_callers": qualname, "result": ct.get_callers(qualname)}
                )
                tools.append("get_callers")
            else:
                evidence.append(
                    {"get_impact": qualname, "result": ct.get_impact(qualname, depth=2)}
                )
                tools.append("get_impact")
        return {"evidence": evidence, "tool_calls": tools}

    def docs_lookup(s):
        query = s["route"].get("search_query") or s["question"]
        hits = ct.search_docs(query, top_k=3)
        return {
            "evidence": [{"search_docs": query, "result": hits}],
            "tool_calls": ["search_docs"],
        }

    def answer(s) -> Command[Literal["agent", "__end__"]]:
        if s.get("evidence"):
            evidence = json.dumps(s["evidence"], ensure_ascii=False)[:8000]
            prompt = f"问题: {s['question']}\n\n工具查询结果(JSON):\n{evidence}\n\n只依据上面的结果回答。"
            if escalate:
                prompt += ESCALATE_RULE
        else:
            prompt = s["question"]
        reply = llm.invoke([SystemMessage(w12a.SYSTEM), HumanMessage(prompt)])
        if escalate and INSUFFICIENT in str(reply.content):
            # the fixed flow could not answer: hand the question to the agent instead of a partial answer
            return Command(
                goto="agent", update={"messages": [reply], "escalated": True}
            )
        return Command(goto=END, update={"messages": [reply]})

    def run_agent_node(s):
        out = agent.invoke({"messages": [HumanMessage(s["question"])]})
        ai = [m for m in out["messages"] if isinstance(m, AIMessage)]
        return {
            "messages": ai,
            "tool_calls": [c["name"] for m in ai for c in m.tool_calls],
        }

    g = StateGraph(RouterState)
    g.add_node("classify", classify)
    g.add_node("code_lookup", code_lookup)
    g.add_node("docs_lookup", docs_lookup)
    g.add_node("answer", answer)
    g.add_node("agent", run_agent_node)
    g.add_edge(START, "classify")
    g.add_edge("code_lookup", "answer")
    g.add_edge("docs_lookup", "answer")
    g.add_edge("agent", END)
    return g.compile(), classifier


def load_store():
    return (
        json.loads(STORE_PATH.read_text(encoding="utf-8"))
        if STORE_PATH.exists()
        else {}
    )


def save_store(store):
    STORE_PATH.write_text(
        json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8"
    )


DESIGNS = {"router": False, "router_escalate": True}


def part_d(lines, pilot):
    from langchain_core.callbacks import UsageMetadataCallbackHandler

    store = load_store()
    tasks = w12a.build_tasks()
    if pilot:
        tasks = [t for t in tasks if t["id"] in ("t01", "t07")]
    jobs = [
        (d, m, t)
        for d in DESIGNS
        for m in MODELS
        for t in tasks
        if f"{d}:{m}:{t['id']}" not in store
    ]
    if jobs:
        estimates = {}
        for _, m, _ in jobs:
            estimates[m] = estimates.get(m, 0) + EST_TOKENS_PER_RUN
        ensure_quota(estimates, margin=1.5)
    for design, model, task in jobs:
        print(f"== {design} {model} {task['id']}: {task['question']}")
        usage = UsageMetadataCallbackHandler()
        graph, _ = build_router(chat_model(model, thinking=False), DESIGNS[design])
        start = time.perf_counter()
        try:
            out = graph.invoke(
                {
                    "question": task["question"],
                    "evidence": [],
                    "tool_calls": [],
                    "messages": [],
                    "escalated": False,
                },
                {"callbacks": [usage]},
            )
            record = summarize(out["messages"], time.perf_counter() - start)
            record["tool_calls"] = out["tool_calls"]
            record["route"] = out["route"]
            record["escalated"] = out.get("escalated", False)
            record["model_calls"] += 1  # the classifier call is not in the state
            totals = list(usage.usage_metadata.values())
            record["prompt_tokens"] = sum(u.get("input_tokens", 0) for u in totals)
            record["completion_tokens"] = sum(u.get("output_tokens", 0) for u in totals)
        except Exception as e:  # noqa: BLE001 - keep the batch going, record the failure
            record = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
        record["model"] = model
        store[f"{design}:{model}:{task['id']}"] = record
        save_store(store)
        print(
            f"   route={record.get('route')} escalated={record.get('escalated')} -> "
            f"{record.get('answer', record.get('error', ''))[:150]!r}"
        )

    agent_store = w13a.load_store()
    lines += [
        "## Part D: router workflow vs agent (13a)" + (" — pilot" if pilot else ""),
        "",
        "| model | design | correct | route as expected | escalated | model calls | tool calls | prompt tok | out tok | seconds |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for model in MODELS:
        for design in [*DESIGNS, "agent"]:
            if design == "agent":
                recs = [agent_store[w13a.key(model, False, t["id"])] for t in tasks]
            else:
                recs = [store[f"{design}:{model}:{t['id']}"] for t in tasks]
            good = [r for r in recs if "error" not in r]
            ok = sum(w13a.grade(t, r) for t, r in zip(tasks, recs))
            if design == "agent":
                routed = escalated = "-"
            else:
                routed = f"{sum(1 for t, r in zip(tasks, recs) if 'error' not in r and r['route']['kind'] == EXPECTED_ROUTE[t['id']])}/{len(tasks)}"
                escalated = sum(1 for r in good if r.get("escalated"))
            lines.append(
                f"| {model} | {design} | {ok}/{len(tasks)} | {routed} | {escalated} | {sum(r['model_calls'] for r in good)} | "
                f"{sum(len(r['tool_calls']) for r in good)} | {sum(r['prompt_tokens'] for r in good)} | "
                f"{sum(r['completion_tokens'] for r in good)} | {sum(r['seconds'] for r in good):.0f} |"
            )
    lines += ["", "Per task:", ""]
    for t in tasks:
        lines.append(
            f"- {t['id']} expected route {EXPECTED_ROUTE[t['id']]} — {t['question']}"
        )
        for model in MODELS:
            agent_r = agent_store[w13a.key(model, False, t["id"])]
            for design in DESIGNS:
                r = store[f"{design}:{model}:{t['id']}"]
                if "error" in r:
                    lines.append(f"  - {model} {design}: ERROR {r['error'][:150]}")
                    continue
                lines.append(
                    f"  - {model} {design}: {'Y' if w13a.grade(t, r) else 'N'} route={r['route']['kind']} "
                    f"escalated={r.get('escalated')} tools={r['tool_calls']} "
                    f"tok={r['prompt_tokens']}+{r['completion_tokens']} (agent {agent_r['prompt_tokens']}+{agent_r['completion_tokens']}) "
                    f"answer={r['answer'][:120]!r}"
                )
    lines.append("")


# ---------- Part E: misroutes and classifier stability ----------
FORCED = {
    "t03": Route(kind="impact", symbol="Client._send_handling_redirects"),
    "t07": Route(kind="docs", search_query="event hooks request response"),
}
STABILITY_RUNS = 5


def part_e(lines):
    from langchain_core.callbacks import UsageMetadataCallbackHandler

    store = load_store()
    tasks = {t["id"]: t for t in w12a.build_tasks()}
    jobs = [
        (m, tid, esc)
        for m in MODELS
        for tid in FORCED
        for esc in (False, True)
        if f"forced:{esc}:{m}:{tid}" not in store
    ]
    stab = [
        (m, temp, t, n)
        for m in MODELS
        for temp in (None, 0)
        for t in tasks
        for n in range(STABILITY_RUNS)
        if f"classify:{temp}:{m}:{t}:{n}" not in store
    ]
    if jobs or stab:
        estimates = {}
        for m, *_ in jobs:
            estimates[m] = estimates.get(m, 0) + EST_TOKENS_PER_RUN
        for m, *_ in stab:
            estimates[m] = estimates.get(m, 0) + 800
        ensure_quota(estimates, margin=1.5)
    for model, tid, esc in jobs:
        print(f"== forced misroute {model} {tid} escalate={esc}")
        usage = UsageMetadataCallbackHandler()
        graph, _ = build_router(chat_model(model, thinking=False), esc, FORCED[tid])
        start = time.perf_counter()
        out = graph.invoke(
            {
                "question": tasks[tid]["question"],
                "evidence": [],
                "tool_calls": [],
                "messages": [],
                "escalated": False,
            },
            {"callbacks": [usage]},
        )
        record = summarize(out["messages"], time.perf_counter() - start)
        record["tool_calls"] = out["tool_calls"]
        record["escalated"] = out.get("escalated", False)
        totals = list(usage.usage_metadata.values())
        record["prompt_tokens"] = sum(u.get("input_tokens", 0) for u in totals)
        record["model"] = model
        store[f"forced:{esc}:{model}:{tid}"] = record
        save_store(store)
    for model, temp, tid, n in stab:
        classifier = chat_model(
            model, thinking=False, temperature=temp
        ).with_structured_output(Route, method="function_calling")
        try:
            kind = classifier.invoke(
                [SystemMessage(ROUTER_SYSTEM), HumanMessage(tasks[tid]["question"])]
            ).kind
        except Exception as e:  # noqa: BLE001 - a failed parse is a result too
            kind = f"error:{type(e).__name__}"
        store[f"classify:{temp}:{model}:{tid}:{n}"] = {"kind": kind, "model": model}
        save_store(store)

    lines += [
        "## Part E1: forced misroute (fixed flow cannot answer), with and without escalation",
        "",
        "| model | task | forced route | escalate | correct | escalated | tools | prompt tok | answer |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for model in MODELS:
        for tid, route in FORCED.items():
            for esc in (False, True):
                r = store[f"forced:{esc}:{model}:{tid}"]
                lines.append(
                    f"| {model} | {tid} | {route.kind} | {esc} | {w13a.grade(tasks[tid], r)} | {r['escalated']} | "
                    f"{r['tool_calls']} | {r['prompt_tokens']} | {r['answer'][:90]!r} |"
                )
    lines += [
        "",
        f"## Part E2: classifier stability ({STABILITY_RUNS} runs per question)",
        "",
        "| model | temperature | questions with >1 distinct route | runs matching expected | details |",
        "|---|---|---|---|---|",
    ]
    for model in MODELS:
        for temp in (None, 0):
            unstable, match, details = 0, 0, []
            for tid in tasks:
                kinds = [
                    store[f"classify:{temp}:{model}:{tid}:{n}"]["kind"]
                    for n in range(STABILITY_RUNS)
                ]
                match += sum(k == EXPECTED_ROUTE[tid] for k in kinds)
                if len(set(kinds)) > 1:
                    unstable += 1
                    details.append(f"{tid}:{'/'.join(kinds)}")
            lines.append(
                f"| {model} | {'default' if temp is None else temp} | {unstable}/{len(tasks)} | "
                f"{match}/{len(tasks) * STABILITY_RUNS} | {'; '.join(details)} |"
            )
    lines.append("")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "offline"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [f"# 13b branching — {mode} ({datetime.now(UTC):%Y-%m-%d %H:%M} UTC)", ""]
    if mode == "offline":
        part_a(lines)
        part_b(lines)
        part_c(lines)
    elif mode == "misroute":
        part_e(lines)
    else:
        part_d(lines, pilot=mode == "pilot")
    with REPORT_PATH.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()


# === 讲给我听(用自己的话回答, 参考答案在 docs/notes.md §2) ===
# 1. 条件边和 Command 都能路由, 什么时候用哪个? Command 不写返回类型注解会怎样?
# 2. Send 的每一路为什么只拿到自己的那份输入? 合并结果时为什么必须有 reducer?
# 3. 默认 RetryPolicy 为什么会重试 BusinessError? 一个"先调模型、再调工具"的节点挂上重试有什么问题?
# 4. Router 工作流比 Agent 省在哪里, 又在哪类题上必须交给 Agent? 分类错了会怎样?
# 5. 如果第 15 周要给这个 Router 加"人工确认", 你会把确认放在哪个节点前后? 为什么?
