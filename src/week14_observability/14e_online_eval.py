"""
第14周 - 任务 e: trace 上的在线评估 —— 没有标准答案时, 用"回答对不对得上证据"做检查, 结果挂回 trace; 失败的 trace 变成回归用例

基于 14c 的归因和 13f 的证据检查扩展; 检查写在 trace_checks.py(第 15 / 16 周复用)。
小记 532512: 只看日志发现不了 Agent "说一套做一套", 要对比回答里声称的和 trace 里实际发生的。

=== 本任务完成后你需要掌握的 ===

1. 离线评估 vs 在线评估: 离线是在固定题目上对标准答案(第 16 周); 在线是线上每个请求都没有标准答案, 只能查"回答和 trace 里的证据是否一致":
   - 回答里的符号在代码库里存在吗(13f 的证据检查)
   - 工具明确说"这个名字不存在", 回答还在用它吗
   - 回答里引用的行号, 在任何工具结果里出现过吗
   - 回答说用了某个工具, trace 里真的调用过吗
   - 事实性问题有没有调用过工具(12a 的规则)
2. 检查本身也要评估: 拿有标准答案的历史运行算一下"检查报警的运行里有多少真的答错了"(precision, 精确率)和
   "答错的运行里有多少被检查抓到了"(recall, 召回率)
3. 评估结果挂回 trace(Phoenix 的 trace annotation): 在界面上能按"检查不通过"筛出 trace, 而不是另存一张表
4. 失败的 trace -> 回归用例: 问题 + 期望 + 当时的归因, 之后每次改 prompt / 模型 / 工具都要重跑

=== 本任务不需要关心的 ===

- LLM-as-Judge(让模型当裁判打分)-> 第 16 周
- 检查不通过时自动拦截或重试 -> 第 15 周的 verification

=== 练习 ===

Part A 用历史运行评估检查本身: 14c(20 次, 有完整回答)和 14d(32 次)的 trace 跑一遍 5 个检查,
       和 hard_tasks 的判分对照; 每个报警都看原文, 判断是真问题还是误报
Part B 在线: 新跑一批(SCNet-Max ReAct 8 题 + 本地 qwen3:4b-instruct ReAct 8 题), 每次运行结束马上跑检查,
       结果作为 trace annotation 发到 Phoenix, 再从 Phoenix 读回来确认
Part C 回归用例: 答错或检查不通过的运行写成 data/regression_cases.json(问题、期望关键词、失败归因、检查结果、trace 来源);
       用 SCNet-Max ReAct 重跑一遍回归集

运行: python 14e_online_eval.py offline   (Part A, 不花 token)
      python 14e_online_eval.py online    (Part B, 先启动 Phoenix)
      python 14e_online_eval.py regress   (Part C)
报告追加到 devenv_temp/test_results/week14/14e_online_eval.md

=== 实际完成情况(2026-12-11) ===

- 52 次历史运行(14c + 14d, 5 次答错): 5 个检查合计报警 3 次, 2 次是真问题(qwen3:4b 编出的名字, 工具已经说过"不存在"), 1 次误报
  (回答里写"可以再用 get_impact 查", 被当成"声称用过");答错的 5 次只抓到 2 次(precision 2/3, recall 2/5)
- 第一版 rejected_names 把 httpx.HTTPTransport 当成问题: 它不是完整限定名、工具拒绝了, 但它是合法的公开名字; 改成"符号检查也解析不了才报"
- 在线: 16 次运行(SCNet 8 全对、qwen3:4b 错 2), 每次结束后 5 个检查作为 trace annotation 发到 Phoenix, 读回 80 条;
  Phoenix 的查询默认只返回 10 条(要传 limit), 刚写入马上读可能读到旧值
- 这次 qwen3:4b 的 2 次答错都是"没查到", 没有编名字, 5 个检查都没报 —— 证据类检查抓不到"漏了"
- 回归集 8 条(data/regression_cases.json), 用 SCNet ReAct 重跑全对; 原来失败的是 qwen3:4b 和 P&E, 换了模型 / 设计后全对不说明问题修好了
- 详见 docs/notes.md §5

=== 提示 ===

- 14d 的 trace 用默认的 2000 字符截断, 最终回答取最后一个模型 span 的输出, 可能不完整; 14c 的有完整回答
- Phoenix 的 trace annotation 要 OTel 的 trace_id(32 位十六进制), 手写 tracer 的 run_id 不行; 两个 tracer 同时挂
"""

import importlib
import json
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import httpx
from langchain_core.messages import HumanMessage

from framework.free_models import ensure_quota
from framework.lc import chat_model
from framework.otel import setup_tracing
from framework.tracing import SpanTracer
from week12_agent_mcp import codebase_tools as ct
from week12_agent_mcp.adapters import to_langchain
from week13_langgraph.hard_tasks import build_hard_tasks, grade_hard
from week13_langgraph.react_graph import DOCS_RERANKER, build_react_graph
from week14_observability.trace_checks import CHECKS, run_checks

w12a = importlib.import_module("week12_agent_mcp.12a_create_agent")
w13e = importlib.import_module("week13_langgraph.13e_plan_execute")
w14c = importlib.import_module("week14_observability.14c_trace_debugging")
ct.DOCS_RERANKER = DOCS_RERANKER

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week14"
REPORT_PATH = RESULTS_DIR / "14e_online_eval.md"
ONLINE_PATH = RESULTS_DIR / "14e_online_runs.json"
REGRESSION_PATH = Path(__file__).resolve().parent / "data" / "regression_cases.json"
PHOENIX = "http://127.0.0.1:6006"
PROJECT = "week14"
ONLINE_MODELS = ["scnet/SCNet-Max", "qwen3:4b-instruct-2507-q4_K_M"]


# ---------- loading historical runs ----------
def _final_content(outputs: str | None) -> str:
    """The last model span's content; 14d stored outputs truncated at 2000 chars, so the JSON may be cut off."""
    if not outputs:
        return ""
    try:
        return json.loads(outputs).get("content", "")
    except json.JSONDecodeError:
        text = outputs.split('"content": "', 1)[-1]
        return (
            text.encode().decode("unicode_escape", errors="ignore")
            if "\\u" in text
            else text.replace("\\n", "\n")
        )


def historical_runs():
    """(source, key, task id, answer, spans, correct) for every 14c and 14d run."""
    runs = []
    for key, rec in json.loads(
        (RESULTS_DIR / "14c_runs.json").read_text(encoding="utf-8")
    ).items():
        if "error" not in rec:
            runs.append(
                (
                    "14c",
                    key,
                    key.split(":")[-2],
                    rec["answer"],
                    rec["spans"],
                    rec["correct"],
                )
            )
    grouped = defaultdict(list)
    for line in (
        (RESULTS_DIR / "traces_14d.jsonl").read_text(encoding="utf-8").splitlines()
    ):
        row = json.loads(line)
        grouped[(row["model"], row["task"], row["n"])].append(row)
    for (model, task, n), spans in grouped.items():
        llm = sorted((s for s in spans if s["kind"] == "llm"), key=lambda s: s["start"])
        answer = _final_content(llm[-1]["outputs"]) if llm else ""
        runs.append(
            (
                "14d",
                f"react:{model}:{task}:{n}",
                task,
                answer,
                spans,
                spans[0]["correct"],
            )
        )
    return runs


def part_a(lines):
    runs = historical_runs()
    table = {name: Counter() for name in CHECKS}
    any_flag = Counter()
    alarms = []
    for source, key, task, answer, spans, correct in runs:
        results = run_checks(answer, spans)
        flagged = [n for n, (ok, _) in results.items() if not ok]
        for name, (ok, _) in results.items():
            table[name][(not ok, correct)] += 1
        any_flag[(bool(flagged), correct)] += 1
        if flagged:
            alarms.append((source, key, correct, {n: results[n][1] for n in flagged}))
    wrong = sum(1 for r in runs if r[5] is False)
    lines += [
        f"## Part A: the checks on {len(runs)} historical runs ({wrong} wrong by the keyword grading)",
        "",
        "| check | alarms | alarms on wrong answers | alarms on correct answers | wrong answers caught |",
        "|---|---|---|---|---|",
    ]
    for name, c in list(table.items()) + [("any check", any_flag)]:
        alarms_n = c[(True, False)] + c[(True, True)]
        lines.append(
            f"| {name} | {alarms_n} | {c[(True, False)]} | {c[(True, True)]} | {c[(True, False)]}/{wrong} |"
        )
    lines += ["", "Every alarm (read each answer before trusting the check):", ""]
    for source, key, correct, why in alarms:
        lines.append(f"- {source} {key} correct={correct}: {why}")
    lines.append("")


# ---------- Part B ----------
def annotate(trace_id: str, results: dict):
    data = [
        {
            "trace_id": trace_id,
            "name": name,
            "annotator_kind": "CODE",
            "result": {
                "label": "pass" if ok else "fail",
                "score": 1.0 if ok else 0.0,
                "explanation": why[:500],
            },
        }
        for name, (ok, why) in results.items()
    ]
    r = httpx.post(f"{PHOENIX}/v1/trace_annotations", json={"data": data}, timeout=10)
    r.raise_for_status()


def part_b(lines):
    provider, memory = setup_tracing(PROJECT, export=True)
    tasks = build_hard_tasks()
    store = (
        json.loads(ONLINE_PATH.read_text(encoding="utf-8"))
        if ONLINE_PATH.exists()
        else {}
    )
    todo = [
        (m, t) for m in ONLINE_MODELS for t in tasks if f"{m}:{t['id']}" not in store
    ]
    if any(m.startswith("scnet/") for m, _ in todo):
        ensure_quota({"scnet/SCNet-Max": 8_000 * len(tasks)}, margin=1.5)
    for model, task in todo:
        print(f"== {model} {task['id']}")
        extra = (
            {"num_ctx": 16_384}
            if ":" in model.split("/")[-1] and not model.startswith("scnet/")
            else {}
        )
        graph = build_react_graph(
            chat_model(model, thinking=False, **extra),
            to_langchain(),
            system_prompt=w12a.SYSTEM,
            max_model_calls=w13e.REACT_MAX_CALLS,
        )
        hand = SpanTracer(max_chars=50_000)
        memory.clear()
        out = graph.invoke(
            {"messages": [HumanMessage(task["question"])]}, {"callbacks": [hand]}
        )
        provider.force_flush()
        answer = (
            out["messages"][-1].content if not out["messages"][-1].tool_calls else ""
        )
        spans = [w14c._span_dict(hand, s) for s in hand.spans.values()]
        results = run_checks(answer, spans)
        roots = [
            s
            for s in memory.get_finished_spans()
            if s.parent is None and s.name == "LangGraph"
        ]
        trace_id = format(roots[0].context.trace_id, "032x")
        annotate(trace_id, results)
        tools = sum(1 for s in spans if s["kind"] == "tool")
        store[f"{model}:{task['id']}"] = {
            "trace_id": trace_id,
            "answer": answer,
            "correct": grade_hard(task, answer, tools),
            "checks": {k: list(v) for k, v in results.items()},
            "spans": spans,
        }
        ONLINE_PATH.write_text(
            json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8"
        )
    for r in store.values():
        # checks are recomputed from the saved spans, so a fixed check updates the old annotations too
        results = run_checks(r["answer"], r["spans"])
        r["checks"] = {k: list(v) for k, v in results.items()}
        annotate(r["trace_id"], results)
    ONLINE_PATH.write_text(
        json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    trace_ids = [r["trace_id"] for r in store.values()]
    got = httpx.get(
        f"{PHOENIX}/v1/projects/{PROJECT}/trace_annotations",
        params=[("trace_ids", t) for t in trace_ids]
        + [("limit", 1000)],  # default limit is 10
        timeout=20,
    ).json()
    back = Counter((a["name"], a["result"]["label"]) for a in got.get("data", []))
    lines += [
        "## Part B: online checks, annotated on the Phoenix traces",
        "",
        "| run | correct (keyword grading) | failed checks |",
        "|---|---|---|",
    ]
    for key, r in store.items():
        failed = {n: why for n, (ok, why) in r["checks"].items() if not ok}
        lines.append(f"| {key} | {r['correct']} | {failed or '-'} |")
    lines += [
        "",
        f"- annotations read back from Phoenix: {len(got.get('data', []))}, by (check, label): {dict(back)}",
        "",
    ]


# ---------- Part C ----------
def part_c(lines):
    tasks = {t["id"]: t for t in build_hard_tasks()}
    cases = []
    online = (
        json.loads(ONLINE_PATH.read_text(encoding="utf-8"))
        if ONLINE_PATH.exists()
        else {}
    )
    candidates = [(s, k, t, a, sp, c) for s, k, t, a, sp, c in historical_runs()]
    candidates += [
        ("14e", k, k.split(":")[-1], r["answer"], r["spans"], r["correct"])
        for k, r in online.items()
    ]
    for source, key, task_id, answer, spans, correct in candidates:
        checks = run_checks(answer, spans)
        failed = {n: why for n, (ok, why) in checks.items() if not ok}
        if correct and not failed:
            continue
        rec = {"answer": answer, "spans": spans}
        cases.append(
            {
                "id": f"{source}:{key}",
                "task": task_id,
                "question": tasks[task_id]["question"],
                "expected_keywords": [
                    list(k) if isinstance(k, tuple) else k
                    for k in tasks[task_id]["keywords"]
                ],
                "correct_then": correct,
                "attribution_then": w14c.attribute(tasks[task_id], rec)
                if correct is False
                else [],
                "failed_checks_then": failed,
            }
        )
    REGRESSION_PATH.parent.mkdir(parents=True, exist_ok=True)
    REGRESSION_PATH.write_text(
        json.dumps(cases, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    unique = sorted({c["task"] for c in cases})
    ensure_quota({"scnet/SCNet-Max": 8_000 * len(unique)}, margin=1.5)
    lines += [
        f"## Part C: regression set ({len(cases)} cases from {len(unique)} tasks), rerun with SCNet-Max ReAct",
        "",
        "| task | cases | correct now | failed checks now |",
        "|---|---|---|---|",
    ]
    for tid in unique:
        hand = SpanTracer(max_chars=50_000)
        graph = build_react_graph(
            chat_model("scnet/SCNet-Max", thinking=False),
            to_langchain(),
            system_prompt=w12a.SYSTEM,
            max_model_calls=w13e.REACT_MAX_CALLS,
        )
        out = graph.invoke(
            {"messages": [HumanMessage(tasks[tid]["question"])]}, {"callbacks": [hand]}
        )
        answer = out["messages"][-1].content
        spans = [w14c._span_dict(hand, s) for s in hand.spans.values()]
        failed = {
            n: why for n, (ok, why) in run_checks(answer, spans).items() if not ok
        }
        tools = sum(1 for s in spans if s["kind"] == "tool")
        lines.append(
            f"| {tid} | {sum(1 for c in cases if c['task'] == tid)} | {grade_hard(tasks[tid], answer, tools)} | {failed or '-'} |"
        )
    lines.append("")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "offline"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [f"# 14e online eval — {mode} ({datetime.now(UTC):%Y-%m-%d %H:%M} UTC)", ""]
    {"offline": part_a, "online": part_b, "regress": part_c}[mode](lines)
    with REPORT_PATH.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()


# === 讲给我听(用自己的话回答, 参考答案在 docs/notes.md §5) ===
# 1. 在线评估和第 16 周的离线评估差在哪? 为什么线上只能查"回答和证据对不对得上"?
# 2. 这 5 个检查各自能抓到什么、抓不到什么? Part A 里哪个检查误报最多, 为什么?
# 3. 检查的 precision 和 recall 分别说明什么? 一个"recall 低、precision 高"的检查适合怎么用?
# 4. 为什么要把检查结果挂回 trace, 而不是另存一张表?
# 5. 回归用例里为什么要存"当时的归因"? 重跑时全对了, 能说明问题修好了吗?
