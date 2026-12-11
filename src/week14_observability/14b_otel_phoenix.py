"""
第14周 - 任务 b: OpenTelemetry + Phoenix —— 用标准的追踪格式记录 Agent, 在本机界面里看

基于 14a 的手写 tracer(framework/tracing.py)扩展: 同一次运行同时挂手写 tracer 和 OpenTelemetry, 对照两边记下了什么。
OTel 设置在 framework/otel.py; Phoenix 服务端单独一个环境(tools/phoenix/README.md), 只在本机运行。

=== 本任务完成后你需要掌握的 ===

1. OpenTelemetry(OTel, 开放的可观测性标准)的几个角色: TracerProvider(管理 span 的产生)、SpanProcessor(收到结束的 span 怎么处理:
   Simple 立即导出 / Batch 攒一批再导出)、Exporter(发到哪: OTLP HTTP / gRPC、内存、控制台)、Resource(这批 span 来自哪个服务 / 项目)。
   应用只负责导出, 收集和界面是单独的服务(这里是 Phoenix)
2. 自动埋点(auto-instrumentation): OpenInference 的 LangChainInstrumentor 挂在 LangChain 的回调上(和 14a 的手写 tracer 同一个机制),
   不用改业务代码; 不走 LangChain 的代码(第 4 周的 run_agent、codebase_tools 里的业务函数)要手动埋点: tracer.start_as_current_span(...)
3. 两套属性约定(semantic conventions, 语义约定)并存:
   - OpenInference(Phoenix / Arize): openinference.span.kind、llm.model_name、llm.token_count.prompt、input.value ...
   - OTel GenAI(官方, 仍是 Development 状态): gen_ai.operation.name、gen_ai.request.model、gen_ai.usage.input_tokens ...
   字段名不同、含义基本一致; 换工具时要看它认哪一套
4. 上下文传播: 手动 span 在自动 span 里面开, 会自动成为它的子 span(同一个 trace_id), 这和 14a 的 parent_run_id 是同一件事

=== 本任务不需要关心的 ===

- OTel Collector(收集器: 在应用和后端之间做采样、脱敏、转发): 生产里常用, 本机直连 Phoenix
- metrics / logs 两种信号: 本周只用 traces, 指标在 14d 从 trace 里算
- LangSmith: 云服务, 要上传 trace, 需要用户同意后再接(只改环境变量 LANGSMITH_TRACING=true + API key)

=== 练习 ===

Part A(不花 token): ScriptedModel 跑 14a 同一张 ReAct 图, 同时挂手写 tracer 和 OTel; 比 span 数、名字、父子关系、属性
Part B(不花 token): 手动埋点: 给 codebase_tools 的业务函数加 GenAI 约定的 execute_tool span, 看它是否挂到自动埋点的 tool span 下面;
       调用图第一次构建的耗时也做成一个 span
Part C 真实运行(SCNet-Max): 14a 的 ReAct h04、方案 B h03 再跑一次, 两边的模型调用次数和 token 对照; 查 Phoenix 有没有收到

运行: python 14b_otel_phoenix.py offline   (Part A、B)
      python 14b_otel_phoenix.py real      (Part C, 先按 tools/phoenix/README.md 启动 Phoenix)
报告追加到 devenv_temp/test_results/week14/14b_otel_phoenix.md

=== 实际完成情况(2026-12-11) ===

- Phoenix 服务端和主环境装不到一起(依赖 pydantic-ai / fastmcp, 和 mcp==1.30.0 冲突), 单独一个 pipenv(tools/phoenix);
  主环境只装 opentelemetry-sdk / exporter-otlp-proto-http 1.46.1 和 openinference-instrumentation-langchain 0.1.93。
  这台机器的 127.0.0.1:4317(OTLP gRPC 默认端口)被别的进程占着, Phoenix 的 gRPC 改到 14317, 导出器显式发到 6006 的 HTTP 地址
- 自动埋点和手写 tracer 记下的 span 一一对应(11 / 11、12 / 12、53 / 53), 都挂在 LangChain 回调上; OpenInference 多记了完整的输入输出消息和 tool_calls
- 手动埋点的 execute_tool span 自动挂到自动埋点的 tool span 下面; 调用图构建(111 ms)是单独的一条 trace
- 方案 B 的一次运行里, OpenInference 有 1 个模型调用 span 没有 token 数(另一次运行 token 合计只有手写 tracer 的 46%), 手写 tracer 都有;
  OpenInference 的解析函数出错时静默跳过(stop_on_exception), 原因没有查明
- Phoenix 收到了 week14 项目的 trace(/v1/projects)
- 详见 docs/notes.md §2

=== 提示 ===

- 自动埋点要在第一次调用模型之前 instrument; 一个进程只设置一次 TracerProvider
- span 默认要等 BatchSpanProcessor 攒批才发出去, 读结果前调用 provider.force_flush()
"""

import importlib
import json
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from functools import wraps
from pathlib import Path

import httpx
from langchain_core.messages import AIMessage, HumanMessage

from framework.free_models import ensure_quota
from framework.lc import chat_model
from framework.otel import OTLP_ENDPOINT, setup_tracing, tracer
from framework.tracing import SpanTracer
from week12_agent_mcp import codebase_tools as ct
from week12_agent_mcp.adapters import ScriptedModel, to_langchain
from week13_langgraph.hard_tasks import build_hard_tasks
from week13_langgraph.react_graph import DOCS_RERANKER, build_react_graph

w12a = importlib.import_module("week12_agent_mcp.12a_create_agent")
w13e = importlib.import_module("week13_langgraph.13e_plan_execute")
w13f = importlib.import_module("week13_langgraph.13f_multi_agent")
ct.DOCS_RERANKER = DOCS_RERANKER

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week14"
REPORT_PATH = RESULTS_DIR / "14b_otel_phoenix.md"
MODEL = "scnet/SCNet-Max"
PROJECT = "week14"


def _call(name, args, i=0):
    return {"name": name, "args": args, "id": f"call_{i}", "type": "tool_call"}


def otel_rows(spans):
    by_id = {s.context.span_id: s for s in spans}
    rows = []
    for s in sorted(spans, key=lambda s: s.start_time):
        parent = (
            by_id.get(s.parent.span_id).name
            if s.parent and s.parent.span_id in by_id
            else None
        )
        rows.append(
            {
                "name": s.name,
                "kind": s.attributes.get("openinference.span.kind"),
                "parent": parent,
                "trace": format(s.context.trace_id, "032x")[:8],
                "ms": round((s.end_time - s.start_time) / 1e6, 1),
            }
        )
    return rows


def llm_attrs(spans):
    llm = [s for s in spans if s.attributes.get("openinference.span.kind") == "LLM"]
    return sorted(llm[0].attributes) if llm else []


def scripted_run(memory, provider, clear=True):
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
    hand = SpanTracer()
    if clear:
        memory.clear()
    graph.invoke(
        {"messages": [HumanMessage("who calls Client.send")]}, {"callbacks": [hand]}
    )
    provider.force_flush()
    return hand, list(memory.get_finished_spans())


def part_a(lines, provider, memory):
    hand, spans = scripted_run(memory, provider)
    rows = otel_rows(spans)
    lines += [
        "## Part A: hand tracer vs OpenInference auto-instrumentation (scripted ReAct, two parallel tools)",
        "",
        f"- hand tracer: {len(hand.spans)} spans {dict(Counter(s.kind for s in hand.spans.values()))}",
        f"- OTel: {len(spans)} spans {dict(Counter(r['kind'] for r in rows))}, trace ids {sorted({r['trace'] for r in rows})}",
        "",
        "| OTel span | openinference.span.kind | parent | ms |",
        "|---|---|---|---|",
        *[f"| {r['name']} | {r['kind']} | {r['parent']} | {r['ms']} |" for r in rows],
        "",
        f"- attribute keys of the LLM span: {llm_attrs(spans)}",
        "",
    ]


def traced_business(fn, name):
    """Manual span with OTel GenAI attribute names around a plain (non-LangChain) function."""

    @wraps(fn)
    def run(*args, **kwargs):
        with tracer().start_as_current_span(f"execute_tool {name}") as span:
            span.set_attribute("gen_ai.operation.name", "execute_tool")
            span.set_attribute("gen_ai.tool.name", name)
            span.set_attribute(
                "gen_ai.tool.call.arguments",
                json.dumps(kwargs, ensure_ascii=False)[:500],
            )
            result = fn(*args, **kwargs)
            span.set_attribute(
                "result.size", len(json.dumps(result, ensure_ascii=False, default=str))
            )
            return result

    return run


def part_b(lines, provider, memory):
    original = dict(ct.TOOLS)
    ct._graph.cache_clear()

    def build_graph_span():
        with tracer().start_as_current_span("build call graph") as span:
            graph = ct._graph()  # cache was cleared above: this call builds it
            span.set_attribute("callgraph.defs", len(graph.defs))
            return graph

    try:
        for name, (fn, args_model, desc) in original.items():
            ct.TOOLS[name] = (traced_business(fn, name), args_model, desc)
        memory.clear()
        with tracer().start_as_current_span("warm up"):
            build_graph_span()
        _, spans = scripted_run(memory, provider, clear=False)
    finally:
        ct.TOOLS.update(original)
    rows = otel_rows(spans)
    manual = [
        r
        for r in rows
        if r["name"].startswith("execute_tool")
        or r["name"] in ("build call graph", "warm up")
    ]
    lines += [
        "## Part B: manual spans with GenAI attribute names",
        "",
        "| span | parent | ms |",
        "|---|---|---|",
        *[f"| {r['name']} | {r['parent']} | {r['ms']} |" for r in manual],
        "",
        (
            f"- total spans {len(spans)}; manual tool spans inside auto tool spans: "
            f"{sum(1 for r in manual if r['name'].startswith('execute_tool') and r['parent'] in ('find_symbol', 'get_callers'))}/2"
        ),
        "",
    ]


def phoenix_status():
    try:
        r = httpx.get("http://127.0.0.1:6006/v1/projects", timeout=5)
        return r.status_code, [p.get("name") for p in r.json().get("data", [])]
    except Exception as e:  # noqa: BLE001 - report whatever happened
        return None, f"{type(e).__name__}: {e}"


def part_c(lines, provider, memory):
    tasks = {t["id"]: t for t in build_hard_tasks()}
    ensure_quota({MODEL: 80_000}, margin=1.5)
    lines += [
        "## Part C: real runs exported to Phoenix (SCNet-Max)",
        "",
        f"- OTLP endpoint {OTLP_ENDPOINT}",
        "",
    ]
    lines += [
        "| run | hand llm calls | OTel LLM spans | hand input tok | OTel llm.token_count.prompt | hand spans | OTel spans | s |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for design, tid in [("react", "h04"), ("team_B", "h03")]:
        llm = chat_model(MODEL, thinking=False)
        hand = SpanTracer()
        memory.clear()
        start = time.perf_counter()
        if design == "react":
            graph = build_react_graph(
                llm,
                to_langchain(),
                system_prompt=w12a.SYSTEM,
                max_model_calls=w13e.REACT_MAX_CALLS,
            )
            graph.invoke(
                {"messages": [HumanMessage(tasks[tid]["question"])]},
                {"callbacks": [hand]},
            )
        else:
            graph = w13f.build_team(llm, to_langchain(), False, [], [])
            graph.invoke(
                {
                    "question": tasks[tid]["question"],
                    "draft": "",
                    "verdict": "",
                    "rounds": 0,
                    "history": [],
                },
                {"callbacks": [hand]},
            )
        provider.force_flush()
        spans = list(memory.get_finished_spans())
        otel_llm = [
            s for s in spans if s.attributes.get("openinference.span.kind") == "LLM"
        ]
        hand_llm = [s for s in hand.spans.values() if s.kind == "llm"]
        lines.append(
            f"| {design} {tid} | {len(hand_llm)} | {len(otel_llm)} | {sum(s.input_tokens for s in hand_llm)} | "
            f"{sum(s.attributes.get('llm.token_count.prompt', 0) for s in otel_llm)} | {len(hand.spans)} | {len(spans)} | {time.perf_counter() - start:.0f} |"
        )
    status = phoenix_status()
    lines += ["", f"- Phoenix /v1/projects: {status}", ""]


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "offline"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    provider, memory = setup_tracing(PROJECT, export=mode == "real")
    lines = [
        f"# 14b OTel + Phoenix — {mode} ({datetime.now(UTC):%Y-%m-%d %H:%M} UTC)",
        "",
    ]
    if mode == "offline":
        part_a(lines, provider, memory)
        part_b(lines, provider, memory)
    else:
        part_c(lines, provider, memory)
    provider.force_flush()
    with REPORT_PATH.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()


# === 讲给我听(用自己的话回答, 参考答案在 docs/notes.md §2) ===
# 1. TracerProvider、SpanProcessor、Exporter 各管什么? 为什么读结果前要 force_flush?
# 2. 自动埋点和 14a 的手写 tracer 是同一个机制吗? 它们各少记了什么?
# 3. OpenInference 和 OTel GenAI 两套属性名, 你在自己的代码里手动埋点时用哪一套? 为什么?
# 4. Part B 的手动 span 为什么会自动挂到 tool span 下面? 什么情况下会挂不上?
# 5. Phoenix 只监听 127.0.0.1 就安全了吗? 换成公司内部数据时还要做什么?
