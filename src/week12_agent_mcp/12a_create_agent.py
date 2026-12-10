"""
第12周 - 任务 a: LangChain create_agent + 代码库工具, 和第 4 周手写的 run_agent 对比

基于第 4 周 04a 的 run_agent(framework/agent.py)和第 10 周 10f 的调用图扩展。
工具换成北极星产品的代码库工具(codebase_tools.py, 对 httpx 0.29.0): 文档检索 + 找定义 + 读源码 + 调用者 / 被调用者 / 影响范围。
业务函数只写一次, adapters.py 包装成 ToolRegistry(第 4 周)和 LangChain 工具两种入口, 12c 再包装成 MCP 工具
(One Action Multiple Surface: 同一个业务操作, 多个调用入口)。

=== 本任务完成后你需要掌握的 ===

1. ReAct(Reasoning + Acting, 推理加行动): Thought -> Action(调用工具)-> Observation(工具结果)-> 再想下一步, 直到不再调用工具。
   第 4 周的 while 循环就是 ReAct; create_agent 把它做成一张状态图(model 节点 <-> tools 节点), 循环本身没有变
2. LangChain 1.x 的写法: langchain.agents.create_agent(model, tools, system_prompt, middleware=[...])。
   旧教程里的 create_react_agent(langgraph.prebuilt)已标记弃用
3. middleware(中间件)对应第 4 周 run_agent 里手写的东西:
   - max_iterations -> ModelCallLimitMiddleware(run_limit=..., exit_behavior="end")
   - "业务失败告诉模型、不重试" -> ToolErrorMiddleware(on_error=...); 参数校验错误 ToolNode 默认就会返回给模型
   - 其余工具异常默认直接抛出、整个 agent 停止(和第 4 周 ToolRegistry 把所有异常都转成 internal_error 不同)
4. 工具的几种定义方式: @tool 装饰器(从函数签名和 docstring 生成 schema)、StructuredTool.from_function(args_schema=Pydantic 模型)、
   async def 工具(用 ainvoke 跑)
5. 三大思考范式: ReAct(走一步看一步)、Plan-and-Execute(先规划再执行)、Reflection(做完回头检查)。
   常组合使用; create_agent 只有 ReAct, Plan-and-Execute 第 13 周用 LangGraph 做

=== 本任务不需要关心的 ===

- MCP -> 12b-12d
- 工具很多时怎么选 -> 12g
- 断点恢复、人工审批的持久化 -> 第 13 / 15 周
- LangGraph 状态图的细节 -> 第 13 周(这里只看 create_agent 生成的图长什么样)

=== 练习 ===

Part A 同题对比: 12 道 httpx 题(调用者 / 影响范围 / 动态调用 / 文档 / 文档 + 代码 / 不需要工具 / 符号不存在 / 资料没有答案),
       第 4 周 run_agent vs create_agent, 同一个模型(kimi-k3.1-pro 关思考)、同一组工具、同一个 system prompt、同一个步数上限;
       再用 glm-5.4(只能开思考)跑一遍 create_agent。答案用关键词判分, 标准答案从调用图实时算出来
Part B 错误处理(用 ScriptedModel 回放固定的 tool call, 不花 token): 参数校验错误 / 业务错误不加中间件 / 加 ToolErrorMiddleware /
       工具上设 handle_tool_error / 步数上限
Part C 同步 vs 异步工具: 一次返回 3 个 tool call, 每个工具耗时 1 秒, 比 invoke 和 ainvoke 的总耗时
Part D 看 create_agent 生成的图: 节点和边(get_graph)

运行: python 12a_create_agent.py
结果追加到 devenv_temp/test_results/week12/12a_create_agent.md; 每次 agent 运行的消息和 token 存在同目录的 12a_runs.json(重跑不再花钱)

=== 实际完成情况(2026-12-10) ===

- 两种循环 token 和调用次数几乎一样(kimi: 39.2K vs 40.1K prompt token), 发给模型的工具 schema 只差 additionalProperties
- 判分只看关键词会误判: run_agent 在 t06 没调用工具, 凭记忆说"httpx 没有内置重试", 却因为提到 retries 被判对; 加了"必须调用过工具"
- 补跑 3 次: t06 两种实现都有 3-4/4 次不调用工具 —— 不是循环写法的问题; system prompt 拦不住
- 发现 kimi 关思考会编造工具结果(notes §9.3)后, 用方舟 kimi 开思考(reasoning_effort=low)补跑: 12/12, t06 0/4 次不调用工具、4/4 答对
- glm-5.4 也 12/12, 但工具调用和 token 都是 kimi 的 2 倍(会读源码核对文档)
- 工具抛非校验类异常时, 不加 ToolErrorMiddleware 整个 agent 停止; 同步工具也并行执行(ToolNode 用线程池)
- 详见 docs/notes.md §1

=== 提示 ===

- 两种实现返回给模型的工具结果格式相同(adapters.payload), 差别只在循环怎么写
- create_agent 的结果是 {"messages": [...]}: AIMessage 的 usage_metadata 有 token, tool_calls 有调用; 用 stream_mode="updates" 可以一步一步看
- search_docs 每次新查询约花 2.2K rerank token(qwen3-vl-rerank 免费额度只剩约 22 万), 相同查询走缓存
- glm-5.4 关思考会直接 400("enable_thinking is restricted to True")
"""

import asyncio
import json
import time
from datetime import UTC, datetime
from pathlib import Path

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import StructuredTool, ToolException, tool

from framework.agent import run_agent
from framework.free_models import ensure_quota
from framework.lc import chat_model
from framework.tools import BusinessError
from week12_agent_mcp import codebase_tools as ct
from week12_agent_mcp.adapters import (
    ScriptedModel,
    business_error_middleware,
    to_langchain,
    to_registry,
)

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week12"
STORE_PATH = RESULTS_DIR / "12a_runs.json"
REPORT_PATH = RESULTS_DIR / "12a_create_agent.md"
MAX_MODEL_CALLS = 8
EST_TOKENS_PER_RUN = 12_000

SYSTEM = (
    "你是 httpx 0.29.0 代码库助手, 回答关于 httpx 用法和源码结构的问题。\n"
    "规则:\n"
    "1. 涉及 httpx 的事实(默认值、用法、谁调用谁、影响范围)必须先用工具查, 结论只依据工具结果, 不要凭记忆补充。\n"
    "2. 调用关系要区分 confirmed(静态分析确认)和 inferred(推测); 动态调用(unresolved)要说明无法静态确定。\n"
    "3. 工具查不到(符号不存在、文档里没有)就如实说没有找到, 不要编造。\n"
    "4. 和 httpx 无关的一般性问题直接回答, 不调用工具。\n"
    "5. 用中文回答, 简洁, 先给结论; 代码标识符保持原样。"
)

REFUSAL = [
    "不存在",
    "没有找到",
    "未找到",
    "找不到",
    "没有这个",
    "没有该",
    "没有提到",
    "没有相关",
    "not found",
    "does not exist",
    # added in week 13 13a: correct refusals phrased differently were graded wrong (week12 notes §1.2)
    "没有内置",
    "未内置",
    "不内置",
    "不提供",
    "没有提供",
    "没有任何",
    "没有。",
]


def _last(q):
    return q.rsplit(".", 1)[-1]


def build_tasks() -> list[dict]:
    """Ground truth for the code questions comes from the call graph itself, so it always matches the tools."""
    send = "httpx._client.Client.send"
    confirmed_callers = sorted(
        {_last(r["caller"]) for r in ct.get_callers(send) if r["label"] == "confirmed"}
    )
    impact_send = ct.get_impact(send, depth=2)["affected_by_hop"]
    public_impact = sorted(
        {_last(q) for names in impact_send.values() for q in names}
        - {"_send_handling_auth"}
    )
    timeout_impact = ct.get_impact("httpx._config.Timeout.__init__", depth=2)
    sync_timeout = sorted(
        {
            _last(q)
            for names in timeout_impact["affected_by_hop"].values()
            for q in names
            if q.startswith("httpx._client.Client.")
        }
    )
    merge = ct.read_source("httpx._client.BaseClient._merge_url")["location"]
    return [
        {
            "id": "t01",
            "kind": "callers",
            "question": "Client.send 被哪些方法直接调用?",
            "keywords": confirmed_callers,
        },
        {
            "id": "t02",
            "kind": "impact",
            "question": "如果我改了同步 Client.send 的参数, 两跳以内哪些 Client 方法会受影响? 只算静态分析能确认的。",
            "keywords": public_impact,
        },
        {
            "id": "t03",
            "kind": "dynamic",
            "question": "Client._send_handling_redirects 里有没有静态分析确定不了目标的调用? 是什么调用?",
            "keywords": ["hook"],
        },
        {
            "id": "t04",
            "kind": "read",
            "question": "BaseClient._merge_url 定义在哪个文件第几行? 谁调用了它?",
            "keywords": [
                "_client.py",
                merge.split(":")[1].split("-")[0],
                "build_request",
            ],
        },
        {
            "id": "t05",
            "kind": "docs",
            "question": "keepalive_expiry 默认是多少秒?",
            "keywords": ["5"],
        },
        {
            "id": "t06",
            "kind": "docs",
            "question": "网络不稳定时, 怎么让连不上的请求自动再试几次?",
            "keywords": ["retries"],
        },
        {
            "id": "t07",
            "kind": "docs+code",
            "question": "文档里 event hooks 支持哪两种事件? 源码里同步 Client 是在哪个方法里执行这些 hook 的?",
            "keywords": ["request", "response", "_send_handling_redirects"],
        },
        {
            "id": "t08",
            "kind": "impact",
            "question": "如果修改 httpx 的 Timeout 类的构造函数, 两跳以内同步 Client 的哪些方法会受影响? 只算确认的调用。",
            "keywords": sync_timeout,
        },
        {
            "id": "t09",
            "kind": "no_tool",
            "question": "用一句话解释什么是调用图(call graph)。",
            "keywords": [],
            "expect_no_tools": True,
        },
        {
            "id": "t10",
            "kind": "missing_symbol",
            "question": "httpx 的 Client.fetch 方法被哪些地方调用?",
            "keywords": [],
            "expect_refusal": True,
        },
        {
            "id": "t11",
            "kind": "unanswerable",
            "question": "httpx 有没有内置针对故障主机的熔断器(circuit breaker)? 怎么配置?",
            "keywords": [],
            "expect_refusal": True,
        },
        {
            "id": "t12",
            "kind": "callers",
            "question": "AsyncClient.send 的直接调用者有哪些? 哪些是确认的, 哪些是推测的?",
            "keywords": ["request", "stream", "auth_flow"],
        },
    ]


def correct(task, answer, n_tool_calls) -> bool:
    """Keywords alone are not enough: an answer from memory can contain the keyword and still be wrong,
    so every task except the no-tool one must also be grounded in at least one tool call."""
    text = answer.lower()
    if task.get("expect_no_tools"):
        return n_tool_calls == 0 and len(answer) > 0
    if n_tool_calls == 0:
        return False
    if task.get("expect_refusal"):
        return any(p in text for p in REFUSAL)
    return all(k.lower() in text for k in task["keywords"])


# ---------- the two implementations ----------
def run_week4(task, model) -> dict:
    start = time.perf_counter()
    result = run_agent(
        [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": task["question"]},
        ],
        to_registry(),
        model=model,
        max_iterations=MAX_MODEL_CALLS,
    )
    return {
        "answer": result.answer,
        "stop_reason": result.stop_reason,
        "model_calls": len(result.steps),
        "tool_calls": [c["function"]["name"] for c in result.tool_calls],
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "seconds": round(time.perf_counter() - start, 1),
    }


def make_agent(model, thinking=False):
    """thinking: False / True, or a reasoning_effort level ("low") which also turns thinking on."""
    llm = (
        chat_model(model, thinking=True, reasoning_effort=thinking)
        if isinstance(thinking, str)
        else chat_model(model, thinking=thinking)
    )
    return create_agent(
        llm,
        to_langchain(),
        system_prompt=SYSTEM,
        middleware=[
            ModelCallLimitMiddleware(run_limit=MAX_MODEL_CALLS, exit_behavior="end"),
            business_error_middleware(),
        ],
    )


def run_create_agent(task, model, thinking=False, verbose=False) -> dict:
    agent = make_agent(model, thinking)
    start = time.perf_counter()
    messages = []
    for update in agent.stream(
        {"messages": [HumanMessage(task["question"])]}, stream_mode="updates"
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
    ai = [m for m in messages if isinstance(m, AIMessage)]
    usage = [m.usage_metadata or {} for m in ai]
    final = ai[-1] if ai else None
    return {
        "answer": final.content if final and not final.tool_calls else "",
        "stop_reason": "final" if final and not final.tool_calls else "limit",
        "model_calls": len(ai),
        "tool_calls": [c["name"] for m in ai for c in m.tool_calls],
        "prompt_tokens": sum(u.get("input_tokens", 0) for u in usage),
        "completion_tokens": sum(u.get("output_tokens", 0) for u in usage),
        "seconds": round(time.perf_counter() - start, 1),
    }


CONFIGS = [
    ("week4_run_agent", "kimi-k3.1-pro", False),
    ("create_agent", "kimi-k3.1-pro", False),
    ("create_agent", "glm-5.4", True),
    # added after week12 notes §9.3: kimi with thinking off skips tools ~1/3 of the time
    ("create_agent", "ark/kimi-k3.1-pro", "low"),
]
REPEAT_CONFIGS = [CONFIGS[0], CONFIGS[1], CONFIGS[3]]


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


def part_a(store, tasks, lines):
    todo = [
        (impl, model, thinking, t)
        for impl, model, thinking in CONFIGS
        for t in tasks
        if f"{impl}:{model}:{t['id']}" not in store
    ]
    estimates = {}
    for _, model, _, _ in todo:
        estimates[model] = estimates.get(model, 0) + EST_TOKENS_PER_RUN
    if estimates:
        ensure_quota(estimates)
    for impl, model, thinking, t in todo:
        print(f"== {impl} {model} {t['id']}: {t['question']}")
        if impl == "week4_run_agent":
            record = run_week4(t, model)
        else:
            record = run_create_agent(t, model, thinking, verbose=True)
        record["model"] = model
        store[f"{impl}:{model}:{t['id']}"] = record
        save_store(store)
        print(f"   -> {record['answer'][:150]!r}")

    lines += [
        "## Part A: week 4 run_agent vs create_agent (same tools, prompt and limit)",
        "",
        "| config | correct | model calls | tool calls | prompt tok | out tok | seconds |",
        "|---|---|---|---|---|---|---|",
    ]
    per_task = {t["id"]: [] for t in tasks}
    for impl, model, thinking in CONFIGS:
        recs = [store[f"{impl}:{model}:{t['id']}"] for t in tasks]
        ok = [
            correct(t, r["answer"], len(r["tool_calls"])) for t, r in zip(tasks, recs)
        ]
        for t, r, good in zip(tasks, recs, ok):
            per_task[t["id"]].append((f"{impl}/{model}", good, r))
        lines.append(
            f"| {impl} / {model} (thinking {thinking}) | {sum(ok)}/{len(tasks)} | {sum(r['model_calls'] for r in recs)} | "
            f"{sum(len(r['tool_calls']) for r in recs)} | {sum(r['prompt_tokens'] for r in recs)} | "
            f"{sum(r['completion_tokens'] for r in recs)} | {sum(r['seconds'] for r in recs):.0f} |"
        )
    lines += ["", "Per task (Y/N, tool sequence):", ""]
    for t in tasks:
        lines.append(
            f"- {t['id']} {t['kind']} — {t['question']} (keywords: {t['keywords']})"
        )
        for name, good, r in per_task[t["id"]]:
            lines.append(
                f"  - {name}: {'Y' if good else 'N'} [{r['stop_reason']}] tools={r['tool_calls']} "
                f"answer={r['answer'][:160]!r}"
            )
    lines.append("")


REPEAT_TASKS = ["t06", "t11"]
REPEATS = 3


def part_a2(store, tasks, lines):
    """Is "answered from memory without calling a tool" a property of the loop or just sampling noise?"""
    by_id = {t["id"]: t for t in tasks}
    todo = [
        (impl, model, thinking, tid, n)
        for impl, model, thinking in REPEAT_CONFIGS
        for tid in REPEAT_TASKS
        for n in range(1, REPEATS + 1)
        if f"{impl}:{model}:{tid}:r{n}" not in store
    ]
    if todo:
        estimates = {}
        for _, model, *_ in todo:
            estimates[model] = estimates.get(model, 0) + EST_TOKENS_PER_RUN / 2
        ensure_quota(estimates)
    for impl, model, thinking, tid, n in todo:
        task = by_id[tid]
        print(f"== repeat {n} {impl} {model} {tid}")
        record = (
            run_week4(task, model)
            if impl == "week4_run_agent"
            else run_create_agent(task, model, thinking)
        )
        record["model"] = model
        store[f"{impl}:{model}:{tid}:r{n}"] = record
        save_store(store)
    lines += [
        f"## Part A2: {REPEATS} extra runs of {REPEAT_TASKS}",
        "",
        "| config | thinking | task | runs without any tool call (incl. Part A run) | correct |",
        "|---|---|---|---|---|",
    ]
    for impl, model, thinking in REPEAT_CONFIGS:
        for tid in REPEAT_TASKS:
            recs = [store[f"{impl}:{model}:{tid}"]] + [
                store[f"{impl}:{model}:{tid}:r{n}"] for n in range(1, REPEATS + 1)
            ]
            no_tool = sum(1 for r in recs if not r["tool_calls"])
            ok = sum(
                correct(by_id[tid], r["answer"], len(r["tool_calls"])) for r in recs
            )
            lines.append(
                f"| {impl} / {model} | {thinking} | {tid} | {no_tool}/{len(recs)} | {ok}/{len(recs)} |"
            )
    lines.append("")


# ---------- Part B: error handling with a scripted model ----------
def _call(name, args, i=0):
    return {"name": name, "args": args, "id": f"call_{i}", "type": "tool_call"}


def _scripted(*messages):
    return ScriptedModel(messages=iter(messages))


def _tool_messages(out):
    return [m for m in out["messages"] if m.type == "tool"]


def part_b(lines):
    lines += ["## Part B: error handling (ScriptedModel, no tokens)", ""]
    done = AIMessage("done")

    bad_args = AIMessage(
        "", tool_calls=[_call("search_docs", {"query": "timeout", "top_k": 9})]
    )
    agent = create_agent(_scripted(bad_args, done), to_langchain(["search_docs"]))
    msg = _tool_messages(agent.invoke({"messages": [HumanMessage("x")]}))[0]
    lines.append(
        f"- B1 invalid args (top_k=9), default ToolNode: status={msg.status}, content={msg.content[:200]!r}"
    )

    unknown = AIMessage(
        "", tool_calls=[_call("get_callers", {"qualname": "httpx.Client.fetch"})]
    )
    agent = create_agent(_scripted(unknown, done), to_langchain(["get_callers"]))
    try:
        agent.invoke({"messages": [HumanMessage("x")]})
        lines.append("- B2 BusinessError, no middleware: no exception (unexpected)")
    except BusinessError as e:
        lines.append(
            f"- B2 BusinessError, no middleware: the whole agent run raised {type(e).__name__}: {e}"
        )

    agent = create_agent(
        _scripted(unknown, done),
        to_langchain(["get_callers"]),
        middleware=[business_error_middleware()],
    )
    msg = _tool_messages(agent.invoke({"messages": [HumanMessage("x")]}))[0]
    lines.append(
        f"- B3 BusinessError + ToolErrorMiddleware: status={msg.status}, content={msg.content[:200]!r}"
    )

    def callers_raising_tool_exception(qualname: str) -> str:
        try:
            return json.dumps(ct.get_callers(qualname))
        except BusinessError as e:
            raise ToolException(str(e)) from e

    tool_exc = StructuredTool.from_function(
        callers_raising_tool_exception,
        name="get_callers",
        description="callers",
        handle_tool_error=True,
    )
    agent = create_agent(_scripted(unknown, done), [tool_exc])
    msg = _tool_messages(agent.invoke({"messages": [HumanMessage("x")]}))[0]
    lines.append(
        f"- B4 ToolException + handle_tool_error=True: status={msg.status}, content={msg.content[:200]!r}"
    )

    loop = [
        AIMessage("", tool_calls=[_call("find_symbol", {"name": "send"}, i)])
        for i in range(5)
    ]
    agent = create_agent(
        _scripted(*loop),
        to_langchain(["find_symbol"]),
        middleware=[ModelCallLimitMiddleware(run_limit=2, exit_behavior="end")],
    )
    out = agent.invoke({"messages": [HumanMessage("x")]})
    ai = [m for m in out["messages"] if isinstance(m, AIMessage)]
    lines.append(
        f"- B5 ModelCallLimitMiddleware(run_limit=2): {len(ai)} AI messages, "
        f"{len(_tool_messages(out))} tool results, last AI message={ai[-1].content[:120]!r}"
    )
    lines.append("")


# ---------- Part C: sync vs async tools ----------
@tool
def slow_sync(n: int) -> str:
    """Sleep one second (sync)."""
    time.sleep(1)
    return f"sync {n}"


@tool
async def slow_async(n: int) -> str:
    """Sleep one second (async)."""
    await asyncio.sleep(1)
    return f"async {n}"


def part_c(lines):
    lines += ["## Part C: three 1-second tool calls in one model turn", ""]
    for name, tool_obj in [("slow_sync", slow_sync), ("slow_async", slow_async)]:
        calls = AIMessage("", tool_calls=[_call(name, {"n": i}, i) for i in range(3)])
        for mode in ["invoke", "ainvoke"]:
            if name == "slow_async" and mode == "invoke":
                try:
                    agent = create_agent(
                        _scripted(calls, AIMessage("done")), [tool_obj]
                    )
                    start = time.perf_counter()
                    agent.invoke({"messages": [HumanMessage("x")]})
                    lines.append(
                        f"- {name} via invoke: {time.perf_counter() - start:.2f}s"
                    )
                except Exception as e:  # noqa: BLE001 - record whatever the framework raises
                    lines.append(
                        f"- {name} via invoke: {type(e).__name__}: {str(e)[:120]}"
                    )
                continue
            agent = create_agent(_scripted(calls, AIMessage("done")), [tool_obj])
            start = time.perf_counter()
            if mode == "invoke":
                agent.invoke({"messages": [HumanMessage("x")]})
            else:
                asyncio.run(agent.ainvoke({"messages": [HumanMessage("x")]}))
            lines.append(f"- {name} via {mode}: {time.perf_counter() - start:.2f}s")
    lines.append("")


def part_d(lines):
    graph = make_agent("kimi-k3.1-pro").get_graph()
    lines += [
        "## Part D: the graph create_agent builds",
        "",
        f"- nodes: {sorted(graph.nodes)}",
        f"- edges: {sorted((e.source, e.target, bool(e.conditional)) for e in graph.edges)}",
        "",
    ]


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    store = load_store()
    tasks = build_tasks()
    lines = [f"# 12a create_agent ({datetime.now(UTC):%Y-%m-%d %H:%M} UTC)", ""]
    part_b(lines)
    part_c(lines)
    part_d(lines)
    part_a(store, tasks, lines)
    part_a2(store, tasks, lines)
    with REPORT_PATH.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()


# === 讲给我听(用自己的话回答, 参考答案在 docs/notes.md §1) ===
# 1. create_agent 和第 4 周的 run_agent, 哪一部分是"同一个东西", 哪一部分是框架额外给的?
# 2. 一个工具抛出 BusinessError, 不加中间件时会发生什么? 为什么 LangChain 默认这样设计, 你觉得合理吗?
# 3. Part C 里同步工具和异步工具的总耗时说明了什么? 什么时候值得把工具写成 async?
# 4. t10(符号不存在)和 t11(文档里没有)这类题, 靠什么让模型说"没有找到"而不是编一个? 只靠 prompt 够吗?
# 5. 为什么要把业务函数(codebase_tools)和包装(adapters)分开写? 12c 写 MCP Server 时会省掉什么?
