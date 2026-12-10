"""
第9周 - 第5节 - 任务1: 框架的边界 —— 调试、可观测性、Workflow vs Agent

基于 01a-04a 扩展: 前 4 个任务都在"把手写的换成框架的", 本任务反过来问: 框架让什么变难了? 什么时候不该用?
也是外部小记《Agent 技术演进》的对照实验(只当线索): Workflow(流程写死)和 Agent(模型决定下一步)各自的上限。

=== 本任务完成后你需要掌握的 ===

1. 调试成本: 同一个 bug 在手写代码和 LCEL 链里, 报错的 traceback(调用栈)有多深、多少行指向你自己的代码
   - LCEL 的每一步都包在 Runnable 的 invoke / 线程池 / callback 里, 栈里大部分是框架代码
2. 可观测性: astream_events 不改链就能拿到每个组件的开始 / 结束 / 流式事件; 手写代码要自己插日志
3. Workflow vs Agent:
   - LCEL 链是 Workflow: 步骤在写代码时就定死了, 可预测、便宜, 但只能处理设计时想到的路径
   - 第 4 周的 run_agent 是 Agent: 每一步由模型决定, 能处理没想到的问题, 但更贵、更难预测
   - LangGraph(第 13 周)是两者之间的"受控自主": 流程图由你画, 某些节点里让模型决定
4. 什么时候用框架、什么时候手写(决策表在 notes §5): 核心抽象(Runnable、prompt、parser、模型适配)值得用;
   一行搞定一切的高层 API 变得最快(1.0 就挪走了一批), 关键流程要能看懂、能替换

=== 本任务不需要关心的 ===

- LangSmith / OpenTelemetry 追踪 -> 第 14 周
- LangGraph 的语法 -> 第 13 周
- LlamaIndex、Haystack 等其他框架: 只在 notes 里列一行, 不动手

=== 练习 ===

Part A 三个注入的 bug, 手写版和 LCEL 版各跑一次, 记录异常类型、traceback 总帧数、其中属于本项目代码的帧数、报错信息是否指出了出错的变量:
- B1 模板变量名写错({query} vs 传入 question)
- B2 拼资料的函数里访问了不存在的 metadata 字段
- B3 期望 JSON 但模型回了普通文字(解析失败)
Part B astream_events: 对 03a 的 RAG 链跑一次, 统计各类事件的数量, 打印检索和模型两步的耗时
Part C Workflow vs Agent(第 4 周的办公工具, qwen4-35b-a3b, 每题 2 次):
- Workflow: LCEL 写死的"抽关键词 -> search_orders -> 取第一个订单 get_order_detail -> 回答"
- Agent: 第 4 周的 run_agent, 4 个工具任模型选
- 3 个问题: 小明的蓝牙耳机到哪了(正好符合写死的流程)/ 小明有几个订单、分别什么状态(要列表, 不该只查第一个)/
  退款多久到账 + Bob 的订单退款了没(要查知识库, 流程里没有这一步)
记录: 完成情况、模型调用次数、token

   运行: python 05a_framework_boundary.py [A|B|C]   (默认全跑)
   结果追加到 devenv_temp/test_results/week09/05a_framework_boundary.md

=== 提示 ===

- "本项目代码的帧" = traceback 里文件路径在 src/ 下的帧
- Workflow 的关键词抽取用 02a 学的 with_structured_output; 订单工具直接调 office_tools.make_registry() 的 registry.execute
"""

# ============================================================
# 你的代码写在下面
# ============================================================

import json
import re
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from pydantic import BaseModel, Field

from framework.agent import run_agent
from framework.chat import stream_chat
from framework.indexing import index_directory
from framework.lc import chat_model
from framework.vector_store import ChromaVectorStore

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "week04_function_calling"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from office_tools import make_registry

RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week09"
DOCS = ROOT / "src" / "week06_chunking" / "data" / "docs"
MODEL = "qwen4-35b-a3b"
SRC = str(ROOT / "src")

# ---------- Part A: the same bugs, hand-written vs LCEL ----------

TEMPLATE = "根据资料回答问题。\n资料: {context}\n问题: {query}"


def hand_b1(question):
    return TEMPLATE.format(context="(无)", question=question)


def lcel_b1(question):
    return (
        ChatPromptTemplate.from_messages([("user", TEMPLATE)]) | chat_model(MODEL)
    ).invoke({"context": "(无)", "question": question})


def format_docs(docs):
    return "\n".join(f"[{d['metadata']['page']}] {d['text']}" for d in docs)


DOCS_WITHOUT_PAGE = [
    {"text": "差旅住宿一线城市 600 元", "metadata": {"source": "travel.docx"}}
]


def hand_b2(question):
    return f"资料: {format_docs(DOCS_WITHOUT_PAGE)}\n问题: {question}"


def lcel_b2(question):
    chain = (
        {
            "context": RunnableLambda(lambda _: DOCS_WITHOUT_PAGE) | format_docs,
            "question": RunnablePassthrough(),
        }
        | ChatPromptTemplate.from_messages(
            [("user", "资料: {context}\n问题: {question}")]
        )
        | chat_model(MODEL)
    )
    return chain.invoke(question)


PLAIN = "用一句话回答, 不要用 JSON: {question}"


def hand_b3(question):
    content, _, _ = stream_chat(
        [{"role": "user", "content": PLAIN.format(question=question)}],
        MODEL,
        print_content=False,
    )
    return json.loads(content)


def lcel_b3(question):
    return (
        ChatPromptTemplate.from_messages([("user", PLAIN)])
        | chat_model(MODEL)
        | JsonOutputParser()
    ).invoke({"question": question})


BUGS = {
    "B1 wrong template variable": (hand_b1, lcel_b1, "query"),
    "B2 missing metadata key": (hand_b2, lcel_b2, "page"),
    "B3 model did not return JSON": (hand_b3, lcel_b3, "JSON"),
}


def describe(fn, hint):
    try:
        fn("出差住宿每晚多少钱?")
        return {"error": None}
    except Exception as e:  # noqa: BLE001 - classify any failure
        frames = traceback.extract_tb(e.__traceback__)
        ours = [f for f in frames if f.filename.startswith(SRC)]
        return {
            "error": f"{type(e).__name__}",
            "frames": len(frames),
            "our_frames": len(ours),
            "last_ours": f"{Path(ours[-1].filename).name}:{ours[-1].lineno} {ours[-1].name}"
            if ours
            else "-",
            "names_hint": hint in str(e),
            "message": str(e).splitlines()[0][:110],
        }


def part_a():
    print("\n## Part A: the same bug, hand-written vs LCEL\n")
    print(
        "| bug | version | exception | traceback frames | frames in src/ | deepest src/ frame | message names the culprit |"
    )
    print("|---|---|---|---|---|---|---|")
    messages = []
    for bug, (hand, lcel, hint) in BUGS.items():
        for version, fn in (("hand-written", hand), ("LCEL", lcel)):
            d = describe(fn, hint)
            if d["error"] is None:
                print(f"| {bug} | {version} | no error | - | - | - | - |")
                continue
            print(
                f"| {bug} | {version} | {d['error']} | {d['frames']} | {d['our_frames']} | {d['last_ours']} | "
                f"{d['names_hint']} |"
            )
            messages.append(f"- {bug} / {version}: {d['message']!r}")
    print("\nerror messages:")
    print("\n".join(messages))


# ---------- Part B: astream_events on the 03a RAG chain ----------


def part_b():
    import asyncio
    import importlib.util

    print("\n## Part B: astream_events on the 03a RAG chain\n")
    spec = importlib.util.spec_from_file_location(
        "task03a", Path(__file__).resolve().parent / "03a_rag_chain.py"
    )
    task03a = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(task03a)
    store = ChromaVectorStore("sample_docs")
    index_directory(store, DOCS)
    chain = task03a.build_lcel_rag(task03a.StoreRetriever(store=store))

    async def collect():
        events, start, marks = [], time.perf_counter(), {}
        async for event in chain.astream_events(
            {"question": "出差去上海, 住宿每晚最多能报多少钱?"}, version="v2"
        ):
            t = time.perf_counter() - start
            events.append(event["event"])
            key = (event["event"].rsplit("_", 1)[0], event.get("name"))
            if event["event"].endswith("_start"):
                marks[key] = t
            elif event["event"].endswith("_end") and key in marks:
                marks[key] = (marks[key], t)
        return events, marks

    events, marks = asyncio.run(collect())
    print(f"- {len(events)} events: {dict(Counter(events))}")
    for (kind, name), span in marks.items():
        if isinstance(span, tuple) and kind in ("on_retriever", "on_chat_model"):
            print(
                f"- {kind} {name}: {span[0]:.2f}s -> {span[1]:.2f}s ({span[1] - span[0]:.2f}s)"
            )


# ---------- Part C: Workflow vs Agent ----------


class OrderQuery(BaseModel):
    keyword: str = Field(
        description="搜索订单用的一个关键词: 商品名或买家名, 只写一个词"
    )


SYSTEM = "你是公司内部的办公助手, 可以使用提供的工具帮员工处理订单、查询制度、发送邮件。今天是 2026-12-09。"
TASKS = {
    "fits the workflow": (
        "小明买的蓝牙耳机现在到哪了?",
        lambda a: bool(re.search("上海", a)),
    ),
    "needs a list": (
        "小明有几个订单? 分别是什么状态?",
        lambda a: bool(re.search("2|两", a) and "耳机" in a and "手机" in a),
    ),
    "needs the knowledge base": (
        "退款一般多久到账? 另外帮我查下 Bob 的订单是不是已经退款了",
        lambda a: bool(
            re.search(r"3\s*[-~到至]\s*5", a) and re.search("已退款|退款了|已经退款", a)
        ),
    ),
}


def workflow(question):
    """Fixed pipeline: extract keyword -> search_orders -> get_order_detail(first hit) -> answer. Returns (answer, calls, tokens)."""
    registry, _ = make_registry()
    model = chat_model(MODEL)
    extract = ChatPromptTemplate.from_messages(
        [("user", "从问题里提取一个搜索订单的关键词。\n问题: {q}")]
    ) | model.with_structured_output(
        OrderQuery, method="function_calling", include_raw=True
    )
    out = extract.invoke({"q": question})
    tokens = (out["raw"].usage_metadata or {}).get("total_tokens", 0)
    keyword = out["parsed"].keyword if out["parsed"] else ""

    def tool(name, **args):
        call = {
            "id": name,
            "type": "function",
            "function": {
                "name": name,
                "arguments": json.dumps(args, ensure_ascii=False),
            },
        }
        return registry.execute(call).payload

    found = tool("search_orders", keyword=keyword)
    orders = (found.get("result") or {}).get("orders") or []
    detail = (
        tool("get_order_detail", order_id=orders[0]["order_id"])
        if orders
        else {"ok": False, "message": "no order"}
    )
    answer_msg = (
        ChatPromptTemplate.from_messages(
            [("user", "根据查询结果回答问题。\n查询结果: {r}\n问题: {q}")]
        )
        | model
    ).invoke({"r": json.dumps(detail, ensure_ascii=False), "q": question})
    tokens += (answer_msg.usage_metadata or {}).get("total_tokens", 0)
    return (
        StrOutputParser().invoke(answer_msg),
        2,
        tokens,
        f"keyword={keyword!r}, hits={len(orders)}",
    )


def agent(question):
    registry, _ = make_registry()
    res = run_agent(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}],
        registry,
        model=MODEL,
        max_iterations=6,
    )
    calls = [c["function"]["name"] for c in res.tool_calls]
    return (
        res.answer,
        len(res.steps),
        res.prompt_tokens + res.completion_tokens,
        f"tools={calls}",
    )


def part_c():
    print(
        f"\n## Part C: Workflow (fixed LCEL pipeline) vs Agent (run_agent), {MODEL}, 2 runs each\n"
    )
    print("| task | approach | done | model calls | avg tokens |")
    print("|---|---|---|---|---|")
    traces = []
    for task, (question, check) in TASKS.items():
        for name, fn in (("Workflow", workflow), ("Agent", agent)):
            runs = [fn(question) for _ in range(2)]
            done = sum(check(r[0]) for r in runs)
            print(
                f"| {task} | {name} | {done}/2 | {runs[0][1]} | {sum(r[2] for r in runs) / 2:.0f} |"
            )
            traces.append((task, name, runs[0]))
            print(".", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    print("\nrun 1 traces:")
    for task, name, (answer, _, _, trace) in traces:
        print(f"- {task} / {name}: {trace}\n  answer: {answer[:120]!r}")


if __name__ == "__main__":
    import contextlib
    from datetime import datetime, timezone

    parts = sys.argv[1:] or ["A", "B", "C"]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "05a_framework_boundary.md"
    with open(out_path, "a", encoding="utf-8") as out, contextlib.redirect_stdout(out):
        print(f"\n\n{'#' * 70}")
        print(
            f"# RUN: {datetime.now(timezone.utc).astimezone():%Y-%m-%d %H:%M:%S %Z}, parts={parts}"
        )
        print(f"{'#' * 70}")
        if "A" in parts:
            part_a()
        if "B" in parts:
            part_b()
        if "C" in parts:
            part_c()
    print(f"Output saved to {out_path}")


"""
=== 检查题(用自己的话回答; 参考答案在 docs/notes.md §5.4) ===

1. 同一个模板变量名写错, 手写版和 LCEL 版的报错哪个更好懂? 为什么 LCEL 的调用栈那么深?
2. astream_events 能看到什么? 想在生产环境知道"每次 RAG 请求里检索花了多久", 用它还是在代码里加 print?
3. "小明有几个订单"为什么难倒了写死的 Workflow? 如果要让 Workflow 支持它, 你要改什么? 改完以后还会有下一个想不到的问题吗?
4. Agent 能处理三类问题, 为什么企业里很多 AI 应用还是用 Workflow?
5. 你会在北极星项目(代码库理解与变更影响分析助手)的哪些部分用 LangChain, 哪些部分保留手写? 说出理由。
"""
