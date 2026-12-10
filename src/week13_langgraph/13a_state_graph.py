"""
第13周 - 任务 a: 从 while 循环到状态图 —— 用 StateGraph 手写第 4 周的 Agent 循环

基于第 4 周 04a 的 run_agent(framework/agent.py)和第 12 周 12a 的 create_agent 扩展。
图写在 react_graph.py(后面几个任务复用), 工具和题目沿用第 12 周(codebase_tools.py + 12a 的 12 道 httpx 题)。
search_docs 的 rerank 换成方舟 doubao-seed-2.1-lite listwise(00_docs_reranker.py, qwen3-vl-rerank 额度不够了)。

=== 本任务完成后你需要掌握的 ===

1. while 循环做 Agent 的局限: 状态只在一个函数的局部变量里, 无法在中途暂停等人确认、进程退出后无法接着跑、
   无法回到某一步重来、加一个分支就要改循环本身。状态图把"状态"和"下一步去哪"都显式写出来, 这些才有地方挂(13b-13c)
2. LangGraph 的四个概念:
   - State: 一个 TypedDict, 整张图共享的数据
   - Node: 普通函数, 输入当前 State, 返回要更新的字段(不是整个 State)
   - Edge: 固定的下一步; Conditional Edge: 路由函数看 State 返回下一个节点名, END 表示结束
   - reducer(归并函数): 字段上的 Annotated[list, add_messages] 决定节点返回的值怎么并进 State;
     没有 reducer 就是覆盖。并行的两个节点写同一个没有 reducer 的字段会直接报错
3. 图在 compile() 之后才是 Runnable(invoke / stream / batch, 第 9 周的协议); get_graph().draw_mermaid() 画图
4. stream_mode: values(每步之后的完整 State)/ updates(每个节点返回的增量)/ messages(模型输出的 token 流)/
   custom(节点或工具里用 get_stream_writer() 自己发进度)
5. 换模型要先测: 同一张图、同一组工具, 不同模型的正确率、跳过工具的比例和 token 差别可能很大(第 12 周 kimi 关思考的教训)

=== 本任务不需要关心的 ===

- checkpointer 和人工介入 -> 13c(这里 compile 时不传 checkpointer)
- Command / Send / 并行分支 -> 13b(这里只在 reducer 演示里用到并行)
- 为什么不直接用 create_agent: 13a 是为了看清它内部是什么; 之后需要自定义节点时(规划、审批、校验)就得自己画图

=== 练习 ===

Part A 手写图 vs create_agent(ScriptedModel 回放固定的 tool call, 不花 token):
       A1 同一串 tool call, 两张图产生的消息序列和工具结果是否相同
       A2 错误: 不存在的工具 / 参数校验失败 / BusinessError / 其他异常
       A3 步数上限: 模型一直要调用工具, max_model_calls=3 时走 finalize
Part B reducer(不花 token): B1 messages 不加 add_messages 会怎样; B2 两个并行节点写同一个字段, 有 / 没有 reducer
Part C 画图: 手写图和 create_agent 图的 Mermaid, 存成 .mmd
Part D stream_mode: 同一次运行在 values / updates / messages / custom 下各收到什么(ScriptedModel, 不花 token)
Part E 选本周的主力模型: 12a 的 12 道题跑手写图, 5 个候选模型 × 关思考 / 开思考(reasoning_effort=low),
       t06(容易不调用工具)和 t11(资料里没有答案)各再跑 3 次; 方舟 kimi(第 12 周 12a 的结果)作参照

运行: python 13a_state_graph.py offline   (Part A-D, 不花 token)
      python 13a_state_graph.py pilot     (Part E 每个配置只跑 t01, 看 token 和会不会出错)
      python 13a_state_graph.py full      (Part E 全部)
结果追加到 devenv_temp/test_results/week13/13a_state_graph.md; 每次运行存在 13a_runs.json(重跑不再花钱)

=== 实际完成情况(2026-12-10) ===

- 手写图和 create_agent 回放同一串 tool call, 消息序列完全一样; 手写图多一个 finalize 节点(到上限后不带工具总结一次)
- reducer: messages 不加 add_messages 时后一个节点直接覆盖前一个; 两个并行节点写同一个没有 reducer 的字段 -> InvalidUpdateError
- 工具里用普通 ThreadPoolExecutor 并行时, 子线程拿不到 LangGraph 的上下文, get_stream_writer() 报错(回调和追踪也会丢);
  react_graph 改用 langchain_core 的 ContextThreadPoolExecutor
- Part E: 10 个配置全部 12/12, t06 都没有跳过工具, t11 都是 4/4 —— 这批题对这些模型已经到顶, 选不出高下, 本周按成本和额度选:
  量大的实验用 scnet/SCNet-Max(关思考), 结论用方舟 glm-5.4(关思考, 这批题 token 最少)交叉验证
- 判分发现 12a 的拒答短语表漏了"没有内置""未内置""没有。"等说法, 把正确的拒答判成错; 补全后重判, 12a 的 notes 也改了
- 详见 docs/notes.md §1

=== 提示 ===

- 节点返回 {"messages": [新消息]} 就够了, add_messages 负责追加; 返回整个列表会因为 id 相同被"替换"而不是重复追加
- 12a 的判分函数 correct() 要求除 t09 外都必须调用过工具, 这里直接复用
- 方舟 kimi 只剩约 5 万 token, 本任务不再跑它
"""

import importlib
import json
import operator
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.tools import tool
from langgraph.config import get_stream_writer
from langgraph.errors import InvalidUpdateError
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from framework.free_models import ensure_quota
from framework.lc import chat_model
from week12_agent_mcp import codebase_tools as ct
from week12_agent_mcp.adapters import (
    ScriptedModel,
    business_error_middleware,
    to_langchain,
)
from week13_langgraph.react_graph import (
    DOCS_RERANKER,
    build_react_graph,
    run_graph,
)

w12a = importlib.import_module("week12_agent_mcp.12a_create_agent")
ct.DOCS_RERANKER = DOCS_RERANKER

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week13"
STORE_PATH = RESULTS_DIR / "13a_runs.json"
REPORT_PATH = RESULTS_DIR / "13a_state_graph.md"
MAX_MODEL_CALLS = w12a.MAX_MODEL_CALLS
EST_TOKENS_PER_RUN = 6_000  # pilot: 2.5-4.8K per run on t01

# (model, thinking): False = off, "low" = on with reasoning_effort=low, True = on (platform default effort)
CONFIGS = [
    ("ark/deepseek-v4-pro", False),
    ("ark/deepseek-v4-pro", "low"),
    ("ark/deepseek-v4.1-flash", False),
    ("ark/deepseek-v4.1-flash", "low"),
    ("ark/glm-5.4", False),
    ("ark/glm-5.4", "low"),
    ("ark/doubao-seed-2.1-pro", False),
    ("ark/doubao-seed-2.1-pro", "low"),
    ("scnet/SCNet-Max", False),
    ("scnet/SCNet-Max", True),
]
REPEAT_TASKS = ["t06", "t11"]
REPEATS = 3
W12_REFERENCE = ("create_agent", "ark/kimi-k3.1-pro")  # 12a, thinking low


def llm_for(model, thinking):
    if isinstance(thinking, str):
        return chat_model(model, thinking=True, reasoning_effort=thinking)
    return chat_model(model, thinking=thinking)


def make_graph(model, thinking):
    return build_react_graph(
        llm_for(model, thinking),
        to_langchain(),
        system_prompt=w12a.SYSTEM,
        max_model_calls=MAX_MODEL_CALLS,
    )


# ---------- Part A: hand-written graph vs create_agent, scripted ----------
def _call(name, args, i=0):
    return {"name": name, "args": args, "id": f"call_{i}", "type": "tool_call"}


def _scripted(*messages):
    return ScriptedModel(messages=iter(messages))


def _shape(messages):
    return [
        (type(m).__name__, getattr(m, "status", None), str(m.content)[:60])
        for m in messages
    ]


def part_a(lines):
    lines += ["## Part A: hand-written StateGraph vs create_agent (scripted)", ""]
    script = [
        AIMessage(
            "",
            tool_calls=[
                _call("find_symbol", {"name": "Client.send"}, 0),
                _call("get_callers", {"qualname": "httpx._client.Client.send"}, 1),
            ],
        ),
        AIMessage("", tool_calls=[_call("get_callers", {"qualname": "nope.fetch"}, 2)]),
        AIMessage("done"),
    ]
    question = {"messages": [HumanMessage("who calls Client.send?")]}
    ours = build_react_graph(
        _scripted(*script), to_langchain(), system_prompt="s"
    ).invoke(question)
    theirs = create_agent(
        _scripted(*script),
        to_langchain(),
        system_prompt="s",
        middleware=[business_error_middleware()],
    ).invoke(question)
    same = _shape(ours["messages"]) == _shape(theirs["messages"])
    lines.append(
        f"- A1 same script through both graphs: identical message sequence = {same}, "
        f"{len(ours['messages'])} messages, model_calls in our state = {ours['model_calls']}"
    )
    if not same:
        for a, b in zip(_shape(ours["messages"]), _shape(theirs["messages"])):
            lines.append(f"  - ours {a} | create_agent {b}")

    cases = [
        ("unknown tool", _call("delete_repo", {}, 0)),
        ("invalid args (top_k=9)", _call("search_docs", {"query": "x", "top_k": 9}, 0)),
        ("BusinessError", _call("read_source", {"qualname": "httpx.Client.fetch"}, 0)),
    ]
    for label, call in cases:
        out = build_react_graph(
            _scripted(AIMessage("", tool_calls=[call]), AIMessage("done")),
            to_langchain(),
            system_prompt="s",
        ).invoke({"messages": [HumanMessage("x")]})
        msg = next(m for m in out["messages"] if m.type == "tool")
        lines.append(
            f"- A2 {label}: status={msg.status}, content={msg.content[:150]!r}"
        )

    @tool
    def crash(x: int) -> str:
        """Always crashes."""
        raise RuntimeError("disk on fire")

    try:
        build_react_graph(
            _scripted(
                AIMessage("", tool_calls=[_call("crash", {"x": 1})]), AIMessage("done")
            ),
            [crash],
            system_prompt="s",
        ).invoke({"messages": [HumanMessage("x")]})
        lines.append("- A2 other exception: swallowed (unexpected)")
    except RuntimeError as e:
        lines.append(f"- A2 other exception: the run raised RuntimeError({e})")

    loop = [
        AIMessage("", tool_calls=[_call("find_symbol", {"name": "send"}, i)])
        for i in range(3)
    ]
    out = build_react_graph(
        _scripted(*loop, AIMessage("summary from what I have")),
        to_langchain(["find_symbol"]),
        system_prompt="s",
        max_model_calls=3,
    ).invoke({"messages": [HumanMessage("x")]})
    tools_run = sum(1 for m in out["messages"] if m.type == "tool")
    lines.append(
        f"- A3 max_model_calls=3: model_calls={out['model_calls']}, tool results={tools_run}, "
        f"last message={out['messages'][-1].content!r}"
    )
    lines.append("")


# ---------- Part B: reducers ----------
class NoReducer(TypedDict):
    messages: list


class Fanout(TypedDict):
    results: list


class FanoutAdd(TypedDict):
    results: Annotated[list, operator.add]


def part_b(lines):
    lines += ["## Part B: reducers", ""]
    b = StateGraph(NoReducer)
    b.add_node("first", lambda s: {"messages": ["from first"]})
    b.add_node("second", lambda s: {"messages": ["from second"]})
    b.add_edge(START, "first")
    b.add_edge("first", "second")
    b.add_edge("second", END)
    out = b.compile().invoke({"messages": ["user question"]})
    lines.append(
        f"- B1 no reducer, two nodes in sequence: final messages = {out['messages']}"
    )

    for schema in (Fanout, FanoutAdd):
        g = StateGraph(schema)
        g.add_node("docs", lambda s: {"results": ["docs hit"]})
        g.add_node("code", lambda s: {"results": ["code hit"]})
        g.add_edge(START, "docs")
        g.add_edge(START, "code")
        g.add_edge("docs", END)
        g.add_edge("code", END)
        try:
            out = g.compile().invoke({"results": []})
            lines.append(
                f"- B2 {schema.__name__}, two parallel nodes: results = {out['results']}"
            )
        except InvalidUpdateError as e:
            lines.append(
                f"- B2 {schema.__name__}, two parallel nodes: InvalidUpdateError: {str(e).splitlines()[0]}"
            )
    lines.append("")


# ---------- Part C: graph pictures ----------
def part_c(lines):
    ours = build_react_graph(
        _scripted(AIMessage("x")), to_langchain(), system_prompt="s"
    ).get_graph()
    theirs = create_agent(
        _scripted(AIMessage("x")),
        to_langchain(),
        middleware=[business_error_middleware()],
    ).get_graph()
    lines += ["## Part C: graph structure", ""]
    for name, graph in [("hand-written", ours), ("create_agent", theirs)]:
        mermaid = graph.draw_mermaid()
        (RESULTS_DIR / f"13a_{name}.mmd").write_text(mermaid, encoding="utf-8")
        edges = sorted(
            (e.source, e.target, "conditional" if e.conditional else "fixed")
            for e in graph.edges
        )
        lines += [f"- {name}: nodes {sorted(graph.nodes)}", f"  - edges {edges}"]
    lines += [
        "",
        "Mermaid of the hand-written graph:",
        "",
        "```mermaid",
        ours.draw_mermaid(),
        "```",
        "",
    ]


# ---------- Part D: stream modes ----------
class StreamingScriptedModel(ScriptedModel):
    """GenericFakeChatModel drops tool_calls when streaming; stream_mode="messages" streams the model, so keep them."""

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        message = next(self.messages)
        if message.tool_calls:
            parts = [
                AIMessageChunk(
                    content="",
                    tool_call_chunks=[
                        {
                            "name": c["name"],
                            "args": json.dumps(c["args"]),
                            "id": c["id"],
                            "index": i,
                            "type": "tool_call_chunk",
                        }
                        for i, c in enumerate(message.tool_calls)
                    ],
                )
            ]
        else:
            parts = [
                AIMessageChunk(content=t) for t in re.split(r"(\s)", message.content)
            ]
        for part in parts:
            chunk = ChatGenerationChunk(message=part)
            if run_manager:
                run_manager.on_llm_new_token(str(part.content), chunk=chunk)
            yield chunk


@tool
def slow_lookup(name: str) -> str:
    """Look something up, reporting progress."""
    writer = get_stream_writer()
    for pct in (50, 100):
        writer({"tool": "slow_lookup", "progress": pct})
    return f"found {name}"


def part_d(lines):
    lines += [
        "## Part D: stream_mode (one scripted run: a tool call, then a 6-word answer)",
        "",
    ]
    for mode in ["values", "updates", "messages", "custom"]:
        graph = build_react_graph(
            StreamingScriptedModel(
                messages=iter(
                    [
                        AIMessage(
                            "", tool_calls=[_call("slow_lookup", {"name": "send"})]
                        ),
                        AIMessage("Client.send is called by request"),
                    ]
                )
            ),
            [slow_lookup],
            system_prompt="s",
        )
        events = list(graph.stream({"messages": [HumanMessage("x")]}, stream_mode=mode))
        if mode == "values":
            desc = [f"{len(e['messages'])} msgs" for e in events]
        elif mode == "updates":
            desc = [next(iter(e)) for e in events]
        elif mode == "messages":
            desc = [
                f"{meta['langgraph_node']}:{type(chunk).__name__}:{str(chunk.content)!r}"
                for chunk, meta in events
            ]
        else:
            desc = events
        lines.append(f"- {mode}: {len(events)} events -> {desc}")

    from concurrent.futures import ThreadPoolExecutor

    def node_with_plain_pool(state):
        with ThreadPoolExecutor() as pool:
            pool.submit(lambda: get_stream_writer()({"hello": 1})).result()
        return {"results": ["ok"]}

    g = StateGraph(Fanout)
    g.add_node("n", node_with_plain_pool)
    g.add_edge(START, "n")
    g.add_edge("n", END)
    try:
        list(g.compile().stream({"results": []}, stream_mode="custom"))
        lines.append("- plain ThreadPoolExecutor inside a node: worked")
    except (KeyError, RuntimeError) as e:
        lines.append(
            f"- plain ThreadPoolExecutor inside a node: {type(e).__name__}: {e} "
            "(the worker thread has no LangGraph context; react_graph uses ContextThreadPoolExecutor)"
        )
    lines.append("")


# ---------- Part E: model pilot ----------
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


def key(model, thinking, tid, n=0):
    return f"{model}:{thinking}:{tid}" + (f":r{n}" if n else "")


def run_jobs(store, jobs):
    estimates = {}
    for model, *_ in jobs:
        estimates[model] = estimates.get(model, 0) + EST_TOKENS_PER_RUN
    if estimates:
        ensure_quota(estimates, margin=1.5)
    for model, thinking, task, n in jobs:
        print(
            f"== {model} thinking={thinking} {task['id']}{f' r{n}' if n else ''}: {task['question']}"
        )
        try:
            record = run_graph(
                make_graph(model, thinking), task["question"], verbose=True
            )
        except Exception as e:  # noqa: BLE001 - record API failures instead of losing the batch
            record = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
        record.update(model=model, thinking=thinking)
        store[key(model, thinking, task["id"], n)] = record
        save_store(store)
        print(f"   -> {record.get('answer', record.get('error', ''))[:150]!r}")


def grade(task, r):
    return "error" not in r and w12a.correct(task, r["answer"], len(r["tool_calls"]))


def part_e(store, lines, pilot):
    tasks = w12a.build_tasks()
    by_id = {t["id"]: t for t in tasks}
    if pilot:
        jobs = [
            (m, th, by_id["t01"], 0)
            for m, th in CONFIGS
            if key(m, th, "t01") not in store
        ]
        run_jobs(store, jobs)
        lines += [
            "## Part E pilot (t01 only)",
            "",
            "| config | correct | tools | prompt | out | reasoning | s | error |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for m, th in CONFIGS:
            r = store[key(m, th, "t01")]
            lines.append(
                f"| {m} / {th} | {grade(by_id['t01'], r)} | {r.get('tool_calls')} | {r.get('prompt_tokens')} | "
                f"{r.get('completion_tokens')} | {r.get('reasoning_tokens')} | {r.get('seconds')} | {r.get('error', '')} |"
            )
        lines.append("")
        return

    jobs = [
        (m, th, t, 0)
        for m, th in CONFIGS
        for t in tasks
        if key(m, th, t["id"]) not in store
    ]
    jobs += [
        (m, th, by_id[tid], n)
        for m, th in CONFIGS
        for tid in REPEAT_TASKS
        for n in range(1, REPEATS + 1)
        if key(m, th, tid, n) not in store
    ]
    run_jobs(store, jobs)

    w12 = w12a.load_store()
    rows = [
        (f"{m} / thinking {th}", [store[key(m, th, t["id"])] for t in tasks], m, th)
        for m, th in CONFIGS
    ]
    rows.append(
        (
            "reference: 12a create_agent / ark/kimi-k3.1-pro / low",
            [w12[f"{W12_REFERENCE[0]}:{W12_REFERENCE[1]}:{t['id']}"] for t in tasks],
            None,
            None,
        )
    )
    lines += [
        "## Part E: 12a's 12 tasks through the hand-written graph",
        "",
        "| config | correct | errors | no-tool runs (t06, 4 runs) | t11 correct (4 runs) | model calls | tool calls | prompt tok | out tok | reasoning tok | seconds |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, recs, m, th in rows:
        ok = sum(grade(t, r) for t, r in zip(tasks, recs))
        errors = sum(1 for r in recs if "error" in r)
        if m is None:
            t06, t11 = "-", "-"
        else:
            t06_runs = [store[key(m, th, "t06")]] + [
                store[key(m, th, "t06", n)] for n in range(1, REPEATS + 1)
            ]
            t11_runs = [store[key(m, th, "t11")]] + [
                store[key(m, th, "t11", n)] for n in range(1, REPEATS + 1)
            ]
            t06 = f"{sum(1 for r in t06_runs if 'error' not in r and not r['tool_calls'])}/4"
            t11 = f"{sum(grade(by_id['t11'], r) for r in t11_runs)}/4"
        good = [r for r in recs if "error" not in r]
        lines.append(
            f"| {name} | {ok}/{len(tasks)} | {errors} | {t06} | {t11} | {sum(r['model_calls'] for r in good)} | "
            f"{sum(len(r['tool_calls']) for r in good)} | {sum(r['prompt_tokens'] for r in good)} | "
            f"{sum(r['completion_tokens'] for r in good)} | {sum(r.get('reasoning_tokens', 0) for r in good)} | "
            f"{sum(r['seconds'] for r in good):.0f} |"
        )
    lines += ["", "Per task (Y/N, tools):", ""]
    for t in tasks:
        lines.append(
            f"- {t['id']} {t['kind']} — {t['question']} (keywords: {t['keywords']})"
        )
        for name, recs, *_ in rows:
            r = recs[tasks.index(t)]
            if "error" in r:
                lines.append(f"  - {name}: ERROR {r['error'][:120]}")
            else:
                lines.append(
                    f"  - {name}: {'Y' if grade(t, r) else 'N'} [{r['stop_reason']}] tools={r['tool_calls']} "
                    f"answer={r['answer'][:140]!r}"
                )
    lines.append("")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "offline"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [f"# 13a state graph — {mode} ({datetime.now(UTC):%Y-%m-%d %H:%M} UTC)", ""]
    if mode == "offline":
        part_a(lines)
        part_b(lines)
        part_c(lines)
        part_d(lines)
    else:
        start = time.perf_counter()
        part_e(load_store(), lines, pilot=mode == "pilot")
        lines.append(f"(wall time {time.perf_counter() - start:.0f}s)")
    with REPORT_PATH.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()


# === 讲给我听(用自己的话回答, 参考答案在 docs/notes.md §1) ===
# 1. 手写图里 "model" 节点只返回 {"messages": [reply], "model_calls": n + 1}, 为什么 messages 不会被覆盖, model_calls 却会?
# 2. 第 4 周 run_agent 的 for 循环、if not calls: return、到上限后 finalize, 分别对应图里的哪个节点或哪条边?
# 3. Part B2 没有 reducer 时为什么报错, 而不是"后写的覆盖先写的"? 这个设计防住了什么 bug?
# 4. stream_mode="updates" 和 "messages" 各适合给谁看(日志 / 用户界面)? custom 模式解决了什么问题?
# 5. Part E 里你会按什么标准选本周的主力模型? 只看正确率够不够?
