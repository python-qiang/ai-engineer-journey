"""
第14周 - 任务 c: 用 trace 定位问题 —— 错在哪一层: 工具没查到、模型没用上, 还是转述时写错

基于 14a 的手写 tracer(framework/tracing.py)扩展; 问题来自第 13 周已知的失败:
13f 方案 B 转述时写出不存在的名字、13e 的 Plan-and-Execute 计划方向错 / 漏第二跳、SCNet 的 429 限流。

=== 本任务完成后你需要掌握的 ===

1. 定位的基本问题: 答案缺了一个事实时, 它在 trace 里出现过吗?
   - 没有任何工具结果里有它 -> 检索 / 工具 / 计划的问题(没查到)
   - 工具结果里有, 最终回答里没有 -> 生成的问题(查到了没用上)
   - 嵌套 Agent: 子 Agent 的回答里有、上一层的回答里没有 -> 转述(handoff)丢了
2. 编出来的名字: 找它在 trace 里第一次出现的 span —— 第一次出现在模型输出里(而不是工具结果里), 就是那次模型调用编的
3. 重试在 trace 里是什么样: LangGraph 的 RetryPolicy 重跑节点时, 失败的那次也留下一个带 error 的 span; 只看最终结果看不出发生过重试
4. 这类检查可以自动化: 拿"期望的事实"和"回答里提到的符号"去扫 trace, 输出每次失败的归因; 第 8 周手工做的失败归因(检索 / 生成 / 解析)
   在这里变成了程序

=== 本任务不需要关心的 ===

- Phoenix 界面上的手工点查: 本任务用程序扫 trace(同样的逻辑也能在 Phoenix 的 span 上做)
- 把归因结果做成指标和告警 -> 14d; 挂成在线评估 -> 14e

=== 练习 ===

Part A(不花 token): 用 ScriptedModel 模拟一次 429 限流, 看 RetryPolicy 重试在 trace 里留下了什么
Part B 收集失败(都开 tracer, 工具结果完整保存):
       - SCNet-Max: 13f 方案 B 跑 h03、h07 各 3 次; 13e P&E(去掉 get_impact)跑 h02、h04 各 3 次
       - 本地 qwen3:4b-instruct(非思考版): 13a 的 ReAct 跑 hard_tasks 8 道题(弱模型, 失败多, 免费)
Part C 自动归因: 对每次失败, 漏掉的关键词逐个判断"没查到 / 查到没用上 / 子 Agent 有但转述丢了"; 不存在的符号找第一次出现的 span

运行: python 14c_trace_debugging.py offline   (Part A)
      python 14c_trace_debugging.py real      (Part B、C)
trace 存在 devenv_temp/test_results/week14/traces_14c.jsonl; 报告追加到 14c_trace_debugging.md

=== 实际完成情况(2026-12-11) ===

- 429 重试在 trace 里留下一个带 error 的 model 节点 span 和一个成功的 span; 最终 State 里 model_calls 是 1, 只看结果看不出重试过
- 收集了 20 次运行: 13f 方案 B 6/6 全对、这次没有再写错名字(第 13 周 16 次里 2 次, 低频, 6 次没复现);
  P&E(无 get_impact)h04 3 次错 2 次; 本地 qwen3:4b-instruct 8 题错 3 题
- 自动归因: 9 个漏掉的关键词里 8 个是"没查到"(没有任何工具结果含它), 1 个是"模型中途提到过、最终回答里丢了"
- P&E 的两次失败: 计划第二步就是"用 get_callees 列出内部调用的"(方向反了), 工具序列里 get_callees 占多数
- qwen3:4b 编出了两个不存在的名字(Client.create_ssl_context、httpx._transports.http.HTTPTransport), 第一次出现都在模型输出里, 任何工具结果里都没有
- tracer 原来只记 tool_calls 的名字, 结构化输出的计划(Plan 当作工具调用)在 trace 里看不到内容; 改成同时记参数
- 详见 docs/notes.md §3

=== 提示 ===

- tracer 默认把输入输出截到 2000 字符, 关键词可能在后面; 这里用 SpanTracer(max_chars=50_000)
- 关键词判分有 tuple(任选其一), 归因时按同样的规则找
"""

import importlib
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from langchain_core.exceptions import ModelRateLimitError
from langchain_core.messages import AIMessage, HumanMessage

from framework.free_models import ensure_quota
from framework.lc import chat_model
from framework.tracing import SpanTracer
from week12_agent_mcp import codebase_tools as ct
from week12_agent_mcp.adapters import ScriptedModel, to_langchain
from week13_langgraph.hard_tasks import build_hard_tasks, grade_hard, missing_keywords
from week13_langgraph.react_graph import DOCS_RERANKER, build_react_graph

w12a = importlib.import_module("week12_agent_mcp.12a_create_agent")
w13e = importlib.import_module("week13_langgraph.13e_plan_execute")
w13f = importlib.import_module("week13_langgraph.13f_multi_agent")
ct.DOCS_RERANKER = DOCS_RERANKER

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week14"
TRACES = RESULTS_DIR / "traces_14c.jsonl"
RUNS_PATH = RESULTS_DIR / "14c_runs.json"
REPORT_PATH = RESULTS_DIR / "14c_trace_debugging.md"
SCNET = "scnet/SCNet-Max"
LOCAL = "qwen3:4b-instruct-2507-q4_K_M"
REPEATS = 3


# ---------- Part A ----------
class FlakyModel(ScriptedModel):
    """Raises a request-rate 429 on the first call, then behaves like ScriptedModel."""

    failures: int = 1

    def _generate(self, *args, **kwargs):
        if self.failures > 0:
            self.failures -= 1
            raise ModelRateLimitError(
                "Error code: 429 - Request Rate Reaches Maximum Limit"
            )
        return super()._generate(*args, **kwargs)


def part_a(lines):
    import week13_langgraph.react_graph as rg

    fast = rg.MODEL_RETRY._replace(initial_interval=0.01, jitter=False)
    original = rg.MODEL_RETRY
    rg.MODEL_RETRY = fast
    try:
        graph = build_react_graph(
            FlakyModel(messages=iter([AIMessage("answer")])), [], system_prompt="s"
        )
    finally:
        rg.MODEL_RETRY = original
    tracer = SpanTracer()
    out = graph.invoke({"messages": [HumanMessage("x")]}, {"callbacks": [tracer]})
    lines += [
        "## Part A: one 429, retried by RetryPolicy",
        "",
        f"- final answer {out['messages'][-1].content!r}, model_calls in state {out['model_calls']}",
        "",
        "```text",
        *tracer.tree(),
        "```",
        "",
    ]


# ---------- Part B ----------
def run(design, model, task):
    # Ollama's default context is 4096 tokens (week 10): too small for these tool results
    extra = {"num_ctx": 16_384} if ":" in model else {}
    llm = chat_model(model, thinking=False, **extra)
    tracer = SpanTracer(max_chars=50_000)
    config = {"callbacks": [tracer]}
    if design == "react":
        graph = build_react_graph(
            llm,
            to_langchain(),
            system_prompt=w12a.SYSTEM,
            max_model_calls=w13e.REACT_MAX_CALLS,
        )
        out = graph.invoke({"messages": [HumanMessage(task["question"])]}, config)
        answer = (
            out["messages"][-1].content if not out["messages"][-1].tool_calls else ""
        )
    elif design == "pe_noimpact":
        graph = w13e.build_plan_execute(llm, to_langchain(w13e.NO_IMPACT))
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
        graph = w13f.build_team(llm, to_langchain(), False, [], [])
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
    return tracer, answer


def collect(store):
    tasks = {t["id"]: t for t in build_hard_tasks()}
    plan = [
        ("team_B", SCNET, tid, n)
        for tid in ("h03", "h07")
        for n in range(1, REPEATS + 1)
    ]
    plan += [
        ("pe_noimpact", SCNET, tid, n)
        for tid in ("h02", "h04")
        for n in range(1, REPEATS + 1)
    ]
    plan += [("react", LOCAL, tid, 1) for tid in tasks]
    todo = [p for p in plan if ":".join(map(str, p)) not in store]
    scnet_jobs = sum(1 for p in todo if p[1] == SCNET)
    if scnet_jobs:
        ensure_quota({SCNET: 60_000 * scnet_jobs}, margin=1.3)
    for design, model, tid, n in todo:
        key = ":".join(map(str, (design, model, tid, n)))
        print(f"== {key}")
        try:
            tracer, answer = run(design, model, tasks[tid])
        except Exception as e:  # noqa: BLE001 - a crashed run is a result too
            store[key] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
            RUNS_PATH.write_text(
                json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8"
            )
            continue
        tracer.save(TRACES, key=key, task=tid, design=design, model=model)
        tools = sum(1 for s in tracer.spans.values() if s.kind == "tool")
        store[key] = {
            "answer": answer,
            "correct": grade_hard(tasks[tid], answer, tools),
            "tool_spans": tools,
            "spans": [_span_dict(tracer, s) for s in tracer.spans.values()],
        }
        RUNS_PATH.write_text(
            json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        print(f"   correct={store[key]['correct']}")
    return tasks


def _span_dict(tracer, s):
    return {
        "id": s.id,
        "kind": s.kind,
        "name": s.name,
        "path": tracer.path(s),
        "start": s.start,
        "inputs": s.inputs,
        "outputs": s.outputs,
        "error": s.error,
    }


# ---------- Part C: attribution ----------
def _has(text, keyword):
    options = keyword if isinstance(keyword, (tuple, list)) else (keyword,)
    low = (text or "").lower()
    return any(o.lower() in low for o in options)


def attribute(task, record):
    """For each missing keyword: did any tool return it? did a sub-agent's answer contain it?"""
    spans = sorted(record["spans"], key=lambda s: s["start"])
    tool_out = [s for s in spans if s["kind"] == "tool" and s["name"] != "research"]
    research_out = [s for s in spans if s["kind"] == "tool" and s["name"] == "research"]
    llm_out = [s for s in spans if s["kind"] == "llm"]
    rows = []
    if not record["answer"]:
        return [("(no final answer)", "stopped at the call limit or crashed")]
    for k in missing_keywords(task, record["answer"]):
        in_tools = any(_has(s["outputs"], k) for s in tool_out)
        in_research = any(_has(s["outputs"], k) for s in research_out)
        in_any_llm = any(_has(s["outputs"], k) for s in llm_out)
        if not in_tools:
            verdict = "not retrieved: no tool result contains it"
        elif research_out and in_research:
            verdict = "lost in handoff: the researcher reported it, the orchestrator's answer dropped it"
        elif research_out:
            verdict = "lost inside the researcher: a tool returned it, the researcher's report did not"
        elif in_any_llm:
            verdict = "mentioned by the model mid-run, dropped from the final answer"
        else:
            verdict = "retrieved but not used: a tool returned it, no model output mentions it"
        rows.append((k if isinstance(k, str) else "/".join(k), verdict))
    return rows


def first_appearance(record, symbol):
    for s in sorted(record["spans"], key=lambda s: s["start"]):
        if (
            s["kind"] in ("tool", "llm")
            and symbol.lower() in (s["outputs"] or "").lower()
        ):
            return f"{s['kind']}:{s['name']} at {' > '.join(s['path']) or '-'}"
    return "nowhere in the trace (only in the final answer)"


def tool_sequence(record):
    return [
        s["name"]
        for s in sorted(record["spans"], key=lambda s: s["start"])
        if s["kind"] == "tool"
    ]


def part_c(lines, store, tasks):
    lines += [
        "## Part C: automatic attribution of failures",
        "",
        "| run | correct | missing keyword → where it was lost | unknown symbol → first appearance |",
        "|---|---|---|---|",
    ]
    verdicts = Counter()
    for key, rec in store.items():
        if "error" in rec:
            lines.append(f"| {key} | ERROR | {rec['error'][:120]} | |")
            continue
        task = tasks[key.split(":")[-2]]
        unknown = w13f.unknown_symbols(rec["answer"])
        if rec["correct"] and not unknown:
            continue
        attribution = attribute(task, rec) if not rec["correct"] else []
        verdicts.update(v.split(":")[0] for _, v in attribution)
        lines.append(
            f"| {key} | {rec['correct']} | {'; '.join(f'{k} → {v}' for k, v in attribution) or '-'} | "
            f"{'; '.join(f'{u} → {first_appearance(rec, u)}' for u in unknown) or '-'} |"
        )
    total = Counter(
        (" ".join(k.split(":")[:-2]), r.get("correct"))
        for k, r in store.items()
        if "error" not in r
    )
    lines += [
        "",
        f"- correct by design/model: {dict(total)}",
        f"- attribution counts (per missing keyword): {dict(verdicts)}",
        "",
        "P&E tool sequences on failed runs (direction of the calls):",
        "",
    ]
    for key, rec in store.items():
        if key.startswith("pe_noimpact") and "error" not in rec and not rec["correct"]:
            # the plan itself is a structured-output tool call; these traces were recorded before the tracer kept
            # tool-call arguments, so read the steps from the inputs of the execute node instead
            steps = [
                str(sp["inputs"]).split("当前步骤:")[-1][:160]
                for sp in sorted(rec["spans"], key=lambda sp: sp["start"])
                if sp["kind"] == "chain" and sp["name"] == "execute"
            ]
            lines.append(
                f"- {key}: tools {dict(Counter(tool_sequence(rec)))}; steps {steps}"
            )
    lines.append("")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "offline"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# 14c trace debugging — {mode} ({datetime.now(UTC):%Y-%m-%d %H:%M} UTC)",
        "",
    ]
    if mode == "offline":
        part_a(lines)
    else:
        store = (
            json.loads(RUNS_PATH.read_text(encoding="utf-8"))
            if RUNS_PATH.exists()
            else {}
        )
        tasks = collect(store)
        part_c(lines, store, tasks)
    with REPORT_PATH.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()


# === 讲给我听(用自己的话回答, 参考答案在 docs/notes.md §3) ===
# 1. 回答缺了一个事实, 你按什么顺序在 trace 里找, 才能分清是"没查到"还是"没用上"?
# 2. 为什么嵌套 Agent 要多一种归因("转述丢了")? 在单 Agent 的 trace 里会有这一类吗?
# 3. 一个编出来的名字"第一次出现在模型输出里", 能说明什么, 不能说明什么?
# 4. Part A 里重试留下的失败 span, 在只看最终结果时为什么看不到? 线上为什么要关心它?
# 5. 这套自动归因依赖"期望的关键词"。线上没有标准答案时, 还能用 trace 做哪些检查?
