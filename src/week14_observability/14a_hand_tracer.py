"""
第14周 - 任务 a: 手写 tracer —— 用 LangChain callbacks 记录 span 树, 看清一条 trace 里到底有什么

基于第 9 周 03a 的 callbacks、第 13 周的 react_graph / Plan-and-Execute(13e)/ 多 Agent(13f)扩展。
tracer 写在 framework/tracing.py(SpanTracer), 14b 换成 OpenTelemetry 后两者对照。

=== 本任务完成后你需要掌握的 ===

1. trace(追踪: 一次完整请求的记录)= 一棵 span 树。span(其中一步)有 id、parent、开始结束时间、输入、输出、错误;
   模型调用的 span 还有模型名和 token。LangChain / LangGraph 里每个 runnable(整张图、每个节点、每次模型调用、每个工具)
   都会触发 start / end / error 回调, 带着自己的 run_id 和父级的 parent_run_id —— 把它们记下来就是 trace
2. 为什么 print / log 不够: 日志是一行一行的, 看不出"这次模型调用属于哪个节点、哪个子 Agent", 并行的工具调用还会交错在一起;
   span 有父子关系, 能还原调用树, 也能按节点汇总耗时和 token
3. 父子关系靠上下文传递: 工具在普通线程池里执行时拿不到父 span, 变成孤立的根(13a 遇到过同一个问题: 拿不到 stream writer)
4. trace 的成本: 输入输出要截断(工具结果动辄几十 KB), 并发回调要加锁; 生产里还要考虑采样和脱敏(14b / 第 15 周)

=== 本任务不需要关心的 ===

- OpenTelemetry 的 API 和导出协议 -> 14b
- 用 trace 定位具体的错误 -> 14c
- 汇总成指标和告警 -> 14d

=== 练习 ===

Part A(不花 token): A1 ScriptedModel 跑 13a 的 ReAct 图(一轮里两个并行工具调用), 打印 span 树、按类型计数;
       A2 同样的工具调用放进普通 ThreadPoolExecutor, 工具 span 的父级去哪了
Part B 真实运行(SCNet-Max, 关思考): hard_tasks 的 h04 跑 13e 的 ReAct 和 Plan-and-Execute, h03 跑 13f 的方案 B;
       看三棵树的形状(深度、span 数)、时间和 token 花在哪个节点 / 哪类 span 上
Part C tracer 的数和 13e 的 CallStats 回调计数对得上吗(模型调用次数、token)

运行: python 14a_hand_tracer.py offline   (Part A)
      python 14a_hand_tracer.py real      (Part B、C)
trace 存在 devenv_temp/test_results/week14/traces_14a.jsonl, 报告追加到 14a_hand_tracer.md

=== 实际完成情况(2026-12-11) ===

- 一次 ReAct(两个并行工具调用)= 11 个 span: 7 个 chain(整张图、每个节点、每个路由函数)、2 个 llm、2 个 tool, 深度 3
- 工具放进普通 ThreadPoolExecutor: 工具 span 一个都没记下来(不是变成孤立的根, 是彻底丢了), trace 里只剩整张图和 tools 节点
- 真实运行(SCNet-Max): ReAct 17 个 span、深度 3; P&E 53 个、深度 5; 方案 B 51 个、深度 8(研究员是工具里的一张图)。
  时间几乎全在模型调用上(工具合计 < 0.1 s, 调用图有缓存); 方案 B 88% 的 input token 在研究员里
- 回调 metadata 里的 langgraph_node 只是最内层的节点名: P&E 执行器、方案 B 研究员的模型调用都显示成 "model";
  按祖先路径(execute > model、orchestrate > tools > research)汇总才分得开。嵌套 span 的时间不能直接相加(research 工具的时间包含研究员的模型调用), 并行的 span 时间加起来会超过总耗时
- tracer 记下的模型调用次数和 token 与 13e 的 CallStats 完全一致
- 同一个任务跑两次, P&E 的模型调用从 8 次变成 11 次: trace 只能记录这一次发生了什么
- 详见 docs/notes.md §1

=== 提示 ===

- LangGraph 节点的 span 是 chain 类型, 名字就是节点名; 回调的 metadata 里有 langgraph_node, 可以把模型调用归到节点
- 13f 的研究员是一个工具, 工具里又跑了一张图: 只要上下文传下去, 研究员的模型调用会挂在 research 工具 span 下面
"""

import importlib
import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, MessagesState, StateGraph

from framework.free_models import ensure_quota
from framework.lc import chat_model
from framework.tracing import SpanTracer
from week12_agent_mcp import codebase_tools as ct
from week12_agent_mcp.adapters import ScriptedModel, to_langchain
from week13_langgraph.hard_tasks import build_hard_tasks, grade_hard
from week13_langgraph.react_graph import DOCS_RERANKER, build_react_graph

w12a = importlib.import_module("week12_agent_mcp.12a_create_agent")
w13e = importlib.import_module("week13_langgraph.13e_plan_execute")
w13f = importlib.import_module("week13_langgraph.13f_multi_agent")
ct.DOCS_RERANKER = DOCS_RERANKER

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week14"
TRACES = RESULTS_DIR / "traces_14a.jsonl"
REPORT_PATH = RESULTS_DIR / "14a_hand_tracer.md"
MODEL = "scnet/SCNet-Max"


def _call(name, args, i=0):
    return {"name": name, "args": args, "id": f"call_{i}", "type": "tool_call"}


def kinds(tracer):
    return dict(Counter(s.kind for s in tracer.spans.values()))


def depth(tracer):
    def d(span):
        return 1 + max((d(c) for c in tracer.children(span.id)), default=0)

    return max((d(r) for r in tracer.roots()), default=0)


# ---------- Part A ----------
def part_a(lines):
    lines += ["## Part A: span trees of scripted runs", ""]
    model = ScriptedModel(
        messages=iter(
            [
                AIMessage(
                    "",
                    tool_calls=[
                        _call("find_symbol", {"name": "Client.send"}, 0),
                        _call(
                            "get_callers", {"qualname": "httpx._client.Client.send"}, 1
                        ),
                    ],
                ),
                AIMessage("Client.send is called by request and stream"),
            ]
        )
    )
    graph = build_react_graph(
        model, to_langchain(["find_symbol", "get_callers"]), system_prompt="s"
    )
    tracer = SpanTracer()
    graph.invoke(
        {"messages": [HumanMessage("who calls Client.send")]}, {"callbacks": [tracer]}
    )
    lines += [
        f"- A1 ReAct graph, two parallel tool calls: {len(tracer.spans)} spans {kinds(tracer)}, depth {depth(tracer)}",
        "",
        "```text",
        *tracer.tree(),
        "```",
        "",
    ]

    tools = {t.name: t for t in to_langchain(["find_symbol", "get_callers"])}
    calls = [
        ("find_symbol", {"name": "Client.send"}),
        ("get_callers", {"qualname": "httpx._client.Client.send"}),
    ]

    def plain_pool_node(state):
        with ThreadPoolExecutor() as pool:
            list(pool.map(lambda c: tools[c[0]].invoke(c[1]), calls))
        return {"messages": [AIMessage("done")]}

    g = StateGraph(MessagesState)
    g.add_node("tools", plain_pool_node)
    g.add_edge(START, "tools")
    g.add_edge("tools", END)
    tracer2 = SpanTracer()
    g.compile().invoke({"messages": [HumanMessage("x")]}, {"callbacks": [tracer2]})
    tool_spans = [s for s in tracer2.spans.values() if s.kind == "tool"]
    lines += [
        f"- A2 the same two tools in a plain ThreadPoolExecutor: {len(tracer2.spans)} spans, tool spans recorded: {len(tool_spans)}",
        "",
        "```text",
        *tracer2.tree(),
        "```",
        "",
    ]


# ---------- Part B / C ----------
def by_node(tracer):
    """Seconds and tokens of llm / tool spans, grouped by the LangGraph node they ran in."""
    rows = defaultdict(
        lambda: {
            "llm_calls": 0,
            "llm_s": 0.0,
            "tok_in": 0,
            "tok_out": 0,
            "tool_calls": 0,
            "tool_s": 0.0,
        }
    )
    for s in tracer.spans.values():
        if s.kind == "llm":
            r = rows[s.node or "-"]
            r["llm_calls"] += 1
            r["llm_s"] += s.seconds
            r["tok_in"] += s.input_tokens
            r["tok_out"] += s.output_tokens
        elif s.kind == "tool":
            r = rows[s.node or "-"]
            r["tool_calls"] += 1
            r["tool_s"] += s.seconds
    return rows


def by_path(tracer, levels=3):
    """Model calls grouped by their ancestor path (outer node > tool > inner node), so nested agents are separated."""
    rows = defaultdict(lambda: {"llm_calls": 0, "llm_s": 0.0, "tok_in": 0})
    for s in tracer.spans.values():
        if s.kind == "llm":
            r = rows[" > ".join(tracer.path(s)[:levels]) or "-"]
            r["llm_calls"] += 1
            r["llm_s"] += s.seconds
            r["tok_in"] += s.input_tokens
    return rows


def run_traced(design, task):
    llm = chat_model(MODEL, thinking=False)
    tracer = SpanTracer()
    stats = w13e.CallStats()
    config = {"callbacks": [tracer, stats]}
    start = time.perf_counter()
    if design == "react":
        graph = build_react_graph(
            llm,
            to_langchain(),
            system_prompt=w12a.SYSTEM,
            max_model_calls=w13e.REACT_MAX_CALLS,
        )
        out = graph.invoke({"messages": [HumanMessage(task["question"])]}, config)
        answer = out["messages"][-1].content
    elif design == "plan_execute":
        graph = w13e.build_plan_execute(llm, to_langchain())
        out = graph.invoke(
            {
                "question": task["question"],
                "past": [],
                "plan": [],
                "replans": 0,
                "answer": "",
            },
            config,
        )
        answer = out["answer"]
    else:
        research, verifier = [], []
        graph = w13f.build_team(llm, to_langchain(), False, research, verifier)
        out = graph.invoke(
            {
                "question": task["question"],
                "draft": "",
                "verdict": "",
                "rounds": 0,
                "history": [],
            },
            config,
        )
        answer = out["draft"]
    seconds = time.perf_counter() - start
    tracer.save(
        TRACES,
        task=task["id"],
        design=design,
        model=MODEL,
        at=datetime.now(UTC).isoformat(),
    )
    return tracer, stats, answer, seconds


def part_b(lines):
    tasks = {t["id"]: t for t in build_hard_tasks()}
    plan = [("react", "h04"), ("plan_execute", "h04"), ("team_B", "h03")]
    ensure_quota({MODEL: 150_000}, margin=1.5)
    lines += ["## Part B: real runs (SCNet-Max, thinking off)", ""]
    summary = []
    for design, tid in plan:
        print(f"== {design} {tid}")
        tracer, stats, answer, seconds = run_traced(design, tasks[tid])
        llm_spans = [s for s in tracer.spans.values() if s.kind == "llm"]
        tool_spans = [s for s in tracer.spans.values() if s.kind == "tool"]
        llm_s = sum(s.seconds for s in llm_spans)
        tool_s = sum(s.seconds for s in tool_spans)
        slowest = max(llm_spans + tool_spans, key=lambda s: s.seconds)
        summary.append(
            {
                "design": design,
                "task": tid,
                "correct": grade_hard(tasks[tid], answer, len(tool_spans)),
                "spans": len(tracer.spans),
                "kinds": kinds(tracer),
                "depth": depth(tracer),
                "wall_s": round(seconds, 1),
                "llm_s": round(llm_s, 1),
                "tool_s": round(tool_s, 1),
                "slowest": f"{slowest.kind}:{slowest.name} in node {slowest.node} {slowest.seconds:.1f}s",
                "tracer_llm_calls": len(llm_spans),
                "callstats_llm_calls": stats.calls,
                "tracer_tokens": sum(s.input_tokens for s in llm_spans),
                "callstats_tokens": stats.input_tokens,
                "errors": [
                    f"{s.kind}:{s.name}: {s.error}"
                    for s in tracer.spans.values()
                    if s.error
                ],
            }
        )
        lines += [
            f"### {design} on {tid}",
            "",
            f"- {summary[-1]}",
            "",
            "| node | llm calls | llm s | input tok | output tok | tool calls | tool s |",
            "|---|---|---|---|---|---|---|",
        ]
        for node, r in sorted(by_node(tracer).items(), key=lambda kv: -kv[1]["tok_in"]):
            lines.append(
                f"| {node} | {r['llm_calls']} | {r['llm_s']:.1f} | {r['tok_in']} | {r['tok_out']} | {r['tool_calls']} | {r['tool_s']:.1f} |"
            )
        lines += [
            "",
            "Model calls by ancestor path (the metadata above only knows the innermost node):",
            "",
            "| path | llm calls | llm s | input tok |",
            "|---|---|---|---|",
        ]
        for path, r in sorted(by_path(tracer).items(), key=lambda kv: -kv[1]["tok_in"]):
            lines.append(
                f"| {path} | {r['llm_calls']} | {r['llm_s']:.1f} | {r['tok_in']} |"
            )
        lines += ["", "```text", *tracer.tree(max_depth=6)[:80], "```", ""]
    lines += [
        "## Part C: tracer vs CallStats",
        "",
        "| run | llm calls (tracer / CallStats) | input tokens (tracer / CallStats) |",
        "|---|---|---|",
    ]
    for s in summary:
        lines.append(
            f"| {s['design']} {s['task']} | {s['tracer_llm_calls']} / {s['callstats_llm_calls']} | {s['tracer_tokens']} / {s['callstats_tokens']} |"
        )
    lines.append("")
    (RESULTS_DIR / "14a_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8"
    )


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "offline"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [f"# 14a hand tracer — {mode} ({datetime.now(UTC):%Y-%m-%d %H:%M} UTC)", ""]
    if mode == "offline":
        part_a(lines)
    else:
        part_b(lines)
    with REPORT_PATH.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()


# === 讲给我听(用自己的话回答, 参考答案在 docs/notes.md §1) ===
# 1. 一个 span 至少要记哪些字段? 为什么 parent 是最关键的那个?
# 2. A2 里工具 span 去哪了? 生产环境里这会让你在追踪界面上看到什么现象?
# 3. Part B 里三种设计的 trace 形状(深度、span 数)差在哪? 这和第 13 周的 token 差别是什么关系?
# 4. 时间主要花在模型调用还是工具调用上? 这个结论对"怎么让 Agent 变快"意味着什么?
# 5. trace 里存了完整的 prompt 和工具结果, 上线时要注意什么?
