"""
第15周 - 任务 e: 自纠错(Self-Correction)—— 检查失败后把具体错误反馈给模型重答, 对比笼统的"再检查一遍"

承接第 2 周 04b 的 verification(回答前先验证)、第 3 周 05a 的反馈重试(校验错误交给模型改)和第 14 周 14e 的
无需标准答案的检查(trace_checks.py)。第 3 周的结论是: 把具体错误告诉模型才救得回来, 原样重发 0 条。
这里换成 Agent 回答: 检查能发现的错误(编出不存在的名字、引用工具结果里没有的行号、声称调用过没调用的工具), 能不能靠反馈改对?
检查发现不了的错误(漏查), 笼统地要求"再检查一遍"有没有用? 会不会把本来对的改错?

=== 本任务完成后你需要掌握的 ===

1. 自纠错的三种触发方式: 不纠错 / 每次都追加一轮"请检查一遍"(generic, 笼统)/ 检查失败才追加一轮, 并说清楚哪里错了(targeted, 有针对性)
2. 反馈的质量决定能不能改对: targeted 只能修检查抓得到的错误(14e: 抓得到编名字, 抓不到漏查);
   generic 什么都可能修, 也可能什么都没修, 还可能把对的改错(regression, 回退)
3. 代价: generic 每次都多一轮(成本跟着运行次数走); targeted 只在检查失败时多一轮(成本跟着失败率走)
4. 判断改没改对要用标准答案(这里是 hard_tasks 的判分), 不能用触发纠错的那个检查 —— 模型可能只是把检查报出的名字删掉, 答案仍然不对

=== 本任务不需要关心的 ===

- 写代码场景的"跑测试 -> 报错 -> 修": 15c 里 coder 已经能自己跑代码, 而且自己验证时看到报错会继续改(c5 那次没改好);
  CI 隐藏测试的报错反馈是同一个机制, 这里不再单独做
- 多轮自纠错: 只做一轮(第 3 周 05a 也是第一轮反馈就救回了大部分)
- LLM-as-Judge 当检查器 -> 第 16 周

=== 练习 ===

真实模型, hard_tasks 8 道题, 13a 的 ReAct 图(max 12 次模型调用); 每次运行先得到第一版回答, 再从同一个状态分出两支:
  generic: 追加"请逐条核对结论是否都有工具结果支撑, 有遗漏或错误就用工具补查后重新完整回答"
  targeted: 14e 的检查(符号存在、被工具否定的名字、行号、声称用过的工具、至少调用过工具)有失败才追加具体错误; 都通过就保持原样
  记录: 第一版 / generic / targeted 的正确数、"对 -> 错"的回退数、检查失败数、多花的 token
模型:
  本地 qwen3:4b-instruct(非思考版, 弱模型, 第 14 周 8 题错 3 题, 编过不存在的名字; 免费, 8 题 x 3 轮)
  SCNet-Max(关思考)去掉 get_impact(第 13 周 13e 唯一出过错的配置; 8 题 x 2 轮)—— 看强模型上 generic 会不会把对的改错
  交叉验证: 方舟 glm-5.3-flash(关不掉思考)去掉 get_impact, 8 题 x 2 轮(原计划的 deepseek-v4.1-flash-economy 只剩约 10 万, 试跑 1 题后换掉)

运行: python 15e_self_correction.py real --model M [--rounds N] [--no-impact] [task ids]
      python 15e_self_correction.py report
结果追加到 devenv_temp/test_results/week15/15e_self_correction.md; 运行记录在 15e_runs.json

=== 实际完成情况(2026-12-14) ===

- qwen3:4b: 第一版 17/24; targeted 触发 4 次(都是编名字)全部改对, 21/24; generic 23/24, 补上了 3 次检查抓不到的漏查,
  但多花第一版 3 倍 token
- SCNet 无 get_impact 16/16, 纠错没有收益(generic 多花 1.8 倍); 检查 2 次误报, targeted 没改坏
- glm-5.3-flash 14/16, 检查不报警, generic 补上 1 次漏查
- 56 次里没有一次"对 -> 错"
- 详见 docs/notes.md §5

=== 提示 ===

- 两支都从第一版回答的 messages 接着跑(同一份历史), 所以三者的差别只来自追加的那一条消息
- 检查需要 trace 里的工具结果; 这里直接从 ToolMessage 拼成 14e 检查要的 span 格式
- 本地模型的上下文默认 4096, 要 num_ctx=16384(第 14 周 14c)
"""

import importlib
import json
import sys
import time
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from week12_agent_mcp import codebase_tools as ct
from week12_agent_mcp.adapters import to_langchain
from week13_langgraph.hard_tasks import build_hard_tasks, grade_hard, missing_keywords
from week13_langgraph.react_graph import DOCS_RERANKER, build_react_graph
from week14_observability.trace_checks import run_checks

ct.DOCS_RERANKER = DOCS_RERANKER
w12a = importlib.import_module("week12_agent_mcp.12a_create_agent")
w13e = importlib.import_module("week13_langgraph.13e_plan_execute")

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week15"
REPORT_PATH = RESULTS_DIR / "15e_self_correction.md"
STORE_PATH = RESULTS_DIR / "15e_runs.json"
LOCAL = "qwen3:4b-instruct-2507-q4_K_M"
FIRST_MAX_CALLS = 12
FIX_MAX_CALLS = 8
GENERIC = (
    "请逐条核对你的回答: 每个结论(方法名、行号、调用关系、影响范围)是否都有工具结果支撑? "
    "如果有遗漏、写错或没有依据的地方, 用工具补查后重新给出完整的回答; 确认无误就原样给出最终回答。"
)
TARGETED = (
    "自动检查发现你的回答有以下问题:\n{problems}\n"
    "请用工具核实这些地方, 改正后重新给出完整的回答(不要只删掉有问题的部分, 该补查的要补查)。"
)
CHECK_TEXT = {
    "symbols_exist": "回答里提到的这些名字在 httpx 0.29.0 里找不到",
    "rejected_names": "回答用了工具明确说不存在的名字",
    "line_numbers": "回答引用的这些行号没有出现在任何工具结果里",
    "claimed_tools": "回答声称用过、但实际上没有调用的工具",
    "used_tools": "没有调用任何工具就给出了回答",
}


def spans_from(messages) -> list[dict]:
    return [
        {"kind": "tool", "name": m.name, "outputs": m.content, "error": None}
        for m in messages
        if isinstance(m, ToolMessage)
    ]


def final_answer(messages) -> str:
    last = messages[-1]
    return last.content if isinstance(last, AIMessage) and not last.tool_calls else ""


def n_tool_calls(messages) -> int:
    return sum(len(m.tool_calls) for m in messages if isinstance(m, AIMessage))


def failed_checks(messages) -> dict:
    checks = run_checks(final_answer(messages), spans_from(messages))
    return {k: v[1] for k, v in checks.items() if not v[0]}


def targeted_feedback(failed: dict) -> str:
    problems = "\n".join(f"- {CHECK_TEXT[k]}: {detail}" for k, detail in failed.items())
    return TARGETED.format(problems=problems)


def run_once(model, task, no_impact) -> dict:
    from framework.lc import chat_model

    extra = {"num_ctx": 16_384} if ":" in model else {}
    llm = chat_model(model, thinking=False, **extra)
    tools = to_langchain(w13e.NO_IMPACT) if no_impact else to_langchain()

    def graph(max_calls):
        return build_react_graph(
            llm, tools, system_prompt=w12a.SYSTEM, max_model_calls=max_calls
        )

    def score(messages, base_calls=0):
        answer = final_answer(messages)
        return {
            "correct": grade_hard(task, answer, n_tool_calls(messages)),
            "missing": missing_keywords(task, answer),
            "failed_checks": failed_checks(messages),
            "tool_calls": n_tool_calls(messages) - base_calls,
            "answer": answer[:4000],
        }

    start = time.perf_counter()
    stats = w13e.CallStats()
    first = graph(FIRST_MAX_CALLS).invoke(
        {"messages": [HumanMessage(task["question"])]}, {"callbacks": [stats]}
    )["messages"]
    record = {
        "first": {
            **score(first),
            "prompt_tokens": stats.input_tokens,
            "completion_tokens": stats.output_tokens,
        }
    }
    base = n_tool_calls(first)
    for branch in ("generic", "targeted"):
        if branch == "targeted" and not record["first"]["failed_checks"]:
            record[branch] = {
                **record["first"],
                "triggered": False,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "tool_calls": 0,
            }
            continue
        feedback = (
            GENERIC
            if branch == "generic"
            else targeted_feedback(record["first"]["failed_checks"])
        )
        s = w13e.CallStats()
        out = graph(FIX_MAX_CALLS).invoke(
            {"messages": [*first, HumanMessage(feedback)], "model_calls": 0},
            {"callbacks": [s]},
        )["messages"]
        record[branch] = {
            **score(out, base),
            "triggered": True,
            "feedback": feedback,
            "prompt_tokens": s.input_tokens,
            "completion_tokens": s.output_tokens,
        }
    record["seconds"] = round(time.perf_counter() - start, 1)
    return record


def load_store():
    return json.loads(STORE_PATH.read_text("utf-8")) if STORE_PATH.exists() else {}


def save_store(store):
    # two runs (cloud and local model) write this file at the same time: merge with what is on disk
    merged = {**load_store(), **store}
    STORE_PATH.write_text(json.dumps(merged, ensure_ascii=False, indent=1), "utf-8")


def real(args):
    from framework.free_models import ensure_quota

    opts = {"--model": None, "--rounds": "1"}
    for k in list(opts):
        if k in args:
            i = args.index(k)
            opts[k] = args.pop(i + 1)
            args.pop(i)
    no_impact = "--no-impact" in args
    if no_impact:
        args.remove("--no-impact")
    model, rounds = opts["--model"], int(opts["--rounds"])
    tools = "no_impact" if no_impact else "all"
    tasks = [t for t in build_hard_tasks() if not args or t["id"] in args]
    store = load_store()
    jobs = [
        (t, n)
        for n in range(1, rounds + 1)
        for t in tasks
        if f"{model}|{tools}|{t['id']}|{n}" not in store
    ]
    if jobs and ":" not in model:
        ensure_quota(
            # measured on the pilots: 11-18K tokens per run (first answer + both branches)
            {model: 20_000 * len(jobs)},
            margin=1.15 if model.startswith("ark/") else 1.3,
        )
    for task, n in jobs:
        print(f"== {model} {tools} {task['id']} round {n}", flush=True)
        rec = run_once(model, task, no_impact)
        rec.update(
            task=task["id"],
            round=n,
            model=model,
            provider=model.split("/")[0] if "/" in model else "ollama",
            tools=tools,
        )
        print(
            {
                b: (
                    rec[b]["correct"],
                    len(rec[b]["failed_checks"]),
                    rec[b]["prompt_tokens"],
                )
                for b in ("first", "generic", "targeted")
            },
            flush=True,
        )
        store[f"{model}|{tools}|{task['id']}|{n}"] = rec
        save_store(store)


def report():
    store = load_store()
    groups = {}
    for r in store.values():
        groups.setdefault((r["model"], r["tools"]), []).append(r)
    lines = [
        f"# 15e self-correction ({time.strftime('%Y-%m-%d %H:%M')})",
        "",
        (
            "| model | tools | runs | first correct | first checks failed | generic correct (fixed / broke) | generic extra prompt tokens | "
            "targeted triggered | targeted correct (fixed / broke) | targeted extra prompt tokens | first-run prompt tokens |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for (m, tools), rs in sorted(groups.items()):

        def fb(branch, rs=rs):
            fixed = sum(not r["first"]["correct"] and r[branch]["correct"] for r in rs)
            broke = sum(r["first"]["correct"] and not r[branch]["correct"] for r in rs)
            return (
                f"{sum(r[branch]['correct'] for r in rs)}/{len(rs)} ({fixed} / {broke})"
            )

        lines.append(
            f"| {m} | {tools} | {len(rs)} | {sum(r['first']['correct'] for r in rs)}/{len(rs)} | "
            f"{sum(bool(r['first']['failed_checks']) for r in rs)} | {fb('generic')} | "
            f"{sum(r['generic']['prompt_tokens'] for r in rs)} | {sum(r['targeted']['triggered'] for r in rs)} | "
            f"{fb('targeted')} | {sum(r['targeted']['prompt_tokens'] for r in rs)} | {sum(r['first']['prompt_tokens'] for r in rs)} |"
        )
    lines += ["", "Per run (first / generic / targeted: correct, failed checks):", ""]
    for k, r in sorted(store.items()):
        cells = " / ".join(
            f"{'ok' if r[b]['correct'] else 'X'} {list(r[b]['failed_checks'])}"
            for b in ("first", "generic", "targeted")
        )
        lines.append(f"- {k}: {cells}")
    lines.append("")
    with REPORT_PATH.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "report":
        report()
    else:
        real(sys.argv[2:])


if __name__ == "__main__":
    main()


# === 讲给我听 ===
# 1. generic 和 targeted 的反馈各能修哪类错误? 为什么 targeted 修不了"漏查"?
# 2. 为什么判断"改对了没有"不能用触发纠错的那个检查?
# 3. 两种方式的成本分别跟着什么走? 如果 95% 的回答本来就对, 选哪种?
# 4. "对 -> 错"的回退是怎么发生的? 强模型和弱模型上哪个更容易出现?
# 5. 第 3 周 05a 的反馈重试和这里有什么相同、什么不同?
