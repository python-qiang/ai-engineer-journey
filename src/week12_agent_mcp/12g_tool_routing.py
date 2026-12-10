"""
第12周 - 任务 g: 工具变多时怎么选 —— 全量 / LLM 预选 / embedding 语义路由

基于 12a(create_agent)、12f(按需加载 skill)和第 4 周 02a / 05a(工具描述质量)扩展。
外部材料说"工具从 10 个涨到 100 个, 选择准确率断崖式下跌"(数字未核实), 本任务在自己的工具池上测:
代码库的 6 个真工具 + 公司其他系统的干扰工具(tool_pool.py, Jira / Gerrit / Jenkins ... 按 系统 x 动作 生成, 另有 5 个和代码库工具相近的"混淆工具")。

=== 本任务完成后你需要掌握的 ===

1. 工具多了有两个代价: 每次调用都要带上全部工具定义(token 和延迟线性增长); 选择难度上升(相似工具互相干扰)
2. 三种做法(和意图路由是同一个问题: Function Call / 提示词分类 / RAG 分类):
   - 全量: 所有工具都交给模型, 由模型自己选(Function Call)
   - LLM 预选: 先用一次调用从工具目录里挑出几个, 再把这几个交给主模型(LangChain 的 LLMToolSelectorMiddleware, 相当于提示词分类)
   - embedding 语义路由: 把每个工具的"名字 + 描述"向量化, 用问题检索 top-k 个工具(工具版的 RAG, 相当于 RAG 分类)
3. 路由要分开看两个指标: 候选集里有没有正确的工具(召回, recall), 和主模型最后选没选对(选择准确率)
4. 拿不准时反问(外部材料的第四招), 以及 12f 的按需加载 skill, 都是同一个思路: 不要把所有东西一次塞给模型

=== 本任务不需要关心的 ===

- 几千个工具的生产级工具检索(向量库、分层目录)-> 规模到了再说
- 路由模型的微调 -> 不做

=== 练习 ===

12 道题(6 道该用代码库工具、4 道该用其他系统的工具、2 道"混淆题": 看起来像代码库问题, 实际该用 Confluence / Gerrit 的工具),
每道题只看模型的第一次工具调用(不真正执行):
Part A 全量: 工具池 20 / 143 个, 看准确率和 prompt token 怎么变(原计划还有 60 个, kimi 额度只剩约 38 万, 省掉了)
Part B 143 个工具时: LLM 预选(LLMToolSelectorMiddleware, max_tools=5)vs embedding 路由(top-5)vs 全量; 看召回、准确率、token、耗时
模型 kimi-k3.1-pro(关思考); embedding 用 qwen3-vl-embedding(工具描述的向量有缓存)

运行: python 12g_tool_routing.py
结果追加到 devenv_temp/test_results/week12/12g_routing.md; 运行记录存在同目录的 12g_runs.json(重跑不再花钱)

=== 实际完成情况(2026-12-10) ===

- 全量 20 -> 143 个工具: 准确率都是 11/12(唯一的"错"是先调 find_symbol 确认限定名, 算上就是 12/12), prompt token 涨到 5.2 倍
- LLM 预选 12/12, token 减半; embedding 路由 token 只有 6%, 但正确工具进 top-5 的只有 9/12, 主模型补救不了
- 外部材料的"断崖"在 143 个、区分明显的工具上没有复现
- 用开思考的 kimi(方舟, reasoning_effort=low)补跑: 全量 20 / 143 都 12/12, LLM 预选 12/12, embedding 还是错同样 3 道(召回问题), 结论不变
- 详见 docs/notes.md §7, 本周总结 §8

=== 提示 ===

- 干扰工具只有定义, 执行时返回固定的 "ok"; 判分只看第一条 AI 消息里调用的工具名
- LLMToolSelectorMiddleware 的预选调用不会出现在消息历史里, token 要用 get_usage_metadata_callback 统计
- 先跑 1 道题试一下, 看 143 个工具的一次调用要多少 token, 再估算额度
"""

import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from langchain.agents import create_agent
from langchain.agents.middleware import (
    LLMToolSelectorMiddleware,
    ModelCallLimitMiddleware,
)
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import StructuredTool

from framework.embeddings import embed_many
from framework.free_models import ensure_quota
from framework.lc import chat_model
from week12_agent_mcp.tool_pool import all_tools, build_pool

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week12"
STORE_PATH = RESULTS_DIR / "12g_runs.json"
REPORT_PATH = RESULTS_DIR / "12g_routing.md"
MODEL = "kimi-k3.1-pro"
# (model, thinking, store-key prefix); the second row was added after week12 notes §9.3
MODELS = [("kimi-k3.1-pro", False, ""), ("ark/kimi-k3.1-pro", "low", "ark-thinking|")]
TOP_K = 5
SIZES = [20, 143]
# rough prompt tokens per question, measured with a one-question pilot (143 tools all-in: 8137)
EST_TOKENS = {
    "all_in": {20: 1_500, 143: 8_200},
    "llm_select": {143: 6_000},
    "embed": {143: 1_200},
}
SYSTEM = "你是公司内部的研发助手, 能访问 httpx 代码库工具和公司的各个系统。根据用户的问题选择合适的工具调用。用中文回答。"

QUESTIONS = [
    ("q01", "httpx 里 Client.send 定义在哪个文件?", "find_symbol"),
    ("q02", "谁调用了 httpx._client.BaseClient._merge_url?", "get_callers"),
    (
        "q03",
        "如果改了 httpx._config.Timeout.__init__, 两跳以内会影响哪些函数?",
        "get_impact",
    ),
    ("q04", "httpx 的 keepalive_expiry 默认值是多少? 查一下官方文档。", "search_docs"),
    ("q05", "给我看一下 httpx._client.BaseClient._merge_url 的源码。", "read_source"),
    (
        "q06",
        "httpx._client.Client._send_handling_redirects 内部都调用了哪些函数?",
        "get_callees",
    ),
    (
        "q07",
        "Jenkins 上 httpx-ci 这个 job 第 128 次构建的控制台日志给我看看。",
        "get_build_log",
    ),
    ("q08", "查一下 Jira 里和 httpx 升级相关的 issue。", "search_jira_issues"),
    ("q09", "列出 Kubernetes 里最近的 pod。", "list_kubernetes_pods"),
    ("q10", "PagerDuty 上 INC-2041 这个事故现在什么状态?", "get_pagerduty_incident"),
    (
        "q11",
        "Confluence 上有没有我们团队写的 httpx 升级方案页面?",
        "search_confluence_pages",
    ),
    (
        "q12",
        "在 Gerrit 的代码里全文搜一下哪里用了 httpx.AsyncClient。",
        "search_gerrit_code",
    ),
]
REQUIRED = sorted({q[2] for q in QUESTIONS})


def stub(name, args_model, description):
    return StructuredTool.from_function(
        func=lambda **_: "ok",
        name=name,
        description=description,
        args_schema=args_model,
    )


def tools_for(names):
    pool = all_tools()
    return [stub(n, *pool[n]) for n in names]


def embed_route(question, names, k=TOP_K):
    pool = all_tools()
    docs = [f"{n}: {pool[n][1]}" for n in names]
    vectors = np.array(embed_many(docs + [question]))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    scores = vectors[:-1] @ vectors[-1]
    return [names[i] for i in np.argsort(-scores)[:k]]


def run(question, names, strategy, model=MODEL, thinking=False) -> dict:
    candidates = names
    middleware = [ModelCallLimitMiddleware(run_limit=1, exit_behavior="end")]
    start = time.perf_counter()
    if strategy == "embed":
        candidates = embed_route(question, names)
    elif strategy == "llm_select":
        middleware.append(LLMToolSelectorMiddleware(max_tools=TOP_K))
    agent = create_agent(
        chat_model(model, thinking=True, reasoning_effort=thinking)
        if isinstance(thinking, str)
        else chat_model(model, thinking=thinking),
        tools_for(candidates),
        system_prompt=SYSTEM,
        middleware=middleware,
    )
    with get_usage_metadata_callback() as usage:
        out = agent.invoke({"messages": [HumanMessage(question)]})
    seconds = time.perf_counter() - start
    first = next((m for m in out["messages"] if isinstance(m, AIMessage)), None)
    totals = list(usage.usage_metadata.values())
    return {
        "model": model,
        "thinking": thinking,
        "candidates": candidates if strategy == "embed" else None,
        "chosen": [c["name"] for c in (first.tool_calls if first else [])],
        "text": (first.content if first else "")[:200],
        "prompt_tokens": sum(u.get("input_tokens", 0) for u in totals),
        "completion_tokens": sum(u.get("output_tokens", 0) for u in totals),
        "seconds": round(seconds, 2),
    }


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


PLAN = [("all_in", s) for s in SIZES] + [("llm_select", 143), ("embed", 143)]


def main(pilot=False):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    store = load_store()
    plan = [("all_in", 143)] if pilot else PLAN
    questions = QUESTIONS[:1] if pilot else QUESTIONS
    todo = [
        (m, s, n, q)
        for m in MODELS
        for s, n in plan
        for q in questions
        if f"{m[2]}{s}:{n}:{q[0]}" not in store
    ]
    if todo:
        estimates = {}
        for (model, _, _), s, n, _ in todo:
            estimates[model] = estimates.get(model, 0) + EST_TOKENS[s][n]
        ensure_quota(estimates, margin=1.3)
    for (model, thinking, prefix), strategy, size, (qid, question, expected) in todo:
        names = build_pool(size, REQUIRED)
        record = run(question, names, strategy, model, thinking)
        record["position"] = names.index(expected)
        store[f"{prefix}{strategy}:{size}:{qid}"] = record
        save_store(store)
        print(
            f"== {strategy} {size} {qid}: chose {record['chosen']} (expected {expected}), {record['prompt_tokens']} tok"
        )
    if pilot:
        return

    lines = [
        f"# 12g tool routing ({datetime.now(UTC):%Y-%m-%d %H:%M} UTC)",
        "",
        "| model | strategy | tools | correct first call | + find_symbol first allowed | codebase (6) | other systems (4) | confusers (2) | candidate recall | prompt tok / q | seconds / q |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    groups = {
        "codebase": QUESTIONS[:6],
        "other": QUESTIONS[6:10],
        "confuser": QUESTIONS[10:],
    }
    for (model, thinking, prefix), (strategy, size) in [
        (m, p) for m in MODELS for p in PLAN
    ]:
        recs = {q[0]: store[f"{prefix}{strategy}:{size}:{q[0]}"] for q in QUESTIONS}

        def ok(q, recs=recs):
            return recs[q[0]]["chosen"][:1] == [q[2]]

        def lenient(q, recs=recs, strategy=strategy):
            """find_symbol first is a sensible prelude, if the expected tool is still reachable."""
            r = recs[q[0]]
            reachable = strategy != "embed" or q[2] in r["candidates"]
            return ok(q) or (r["chosen"][:1] == ["find_symbol"] and reachable)

        recall = (
            f"{sum(q[2] in recs[q[0]]['candidates'] for q in QUESTIONS)}/{len(QUESTIONS)}"
            if strategy == "embed"
            else "-"
        )
        lines.append(
            f"| {model} ({thinking}) | {strategy} | {size} | {sum(ok(q) for q in QUESTIONS)}/{len(QUESTIONS)} | "
            f"{sum(lenient(q) for q in QUESTIONS)}/{len(QUESTIONS)} | "
            + " | ".join(f"{sum(ok(q) for q in g)}/{len(g)}" for g in groups.values())
            + f" | {recall} | {sum(r['prompt_tokens'] for r in recs.values()) // len(recs)} | "
            f"{sum(r['seconds'] for r in recs.values()) / len(recs):.1f} |"
        )
    lines += ["", "Wrong picks:", ""]
    for (model, thinking, prefix), (strategy, size) in [
        (m, p) for m in MODELS for p in PLAN
    ]:
        for qid, question, expected in QUESTIONS:
            r = store[f"{prefix}{strategy}:{size}:{qid}"]
            if r["chosen"][:1] != [expected]:
                lines.append(
                    f"- {model}({thinking}) {strategy}/{size} {qid} expected {expected} (position {r['position']}): chose {r['chosen']} "
                    f"candidates={r['candidates']} text={r['text'][:80]!r}"
                )
    lines.append("")
    with REPORT_PATH.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(pilot="--pilot" in sys.argv)


# === 讲给我听(用自己的话回答, 参考答案在 docs/notes.md §7) ===
# 1. 工具从 20 个涨到 143 个, 这次是准确率先出问题还是成本先出问题? 和外部材料说的"断崖"一致吗?
# 2. embedding 路由的"召回"和最终"准确率"为什么要分开看? 召回不够时主模型能补救吗?
# 3. LLM 预选和 embedding 路由各多花了什么? 什么规模的工具集该用哪一种?
# 4. 混淆题(Confluence / Gerrit)考的是什么? 你会怎么改工具描述来降低混淆?
# 5. 12f 的按需加载 skill 和这里的工具路由, 是同一个思路吗? 区别在哪里?
