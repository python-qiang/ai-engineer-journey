"""
第14周 - 任务 f(补做, 第 15 周 15a 之后): LangSmith —— trace、Dataset / Experiment、Prompt 版本

基于 14a 的手写 tracer 和 14b 的 Phoenix 对照, 题目和判分用第 13 周的 hard_tasks、14e 的 trace_checks。
14 周开课复审时把大纲原来的 LangSmith 换成了本机 Phoenix(当时没征求同意上传 trace); 用户注册了 LangSmith 后补上。

=== 本任务完成后你需要掌握的 ===

1. 接入: LangChain / LangGraph 打开 LANGSMITH_TRACING 就自动上报(同样挂在回调上, 和 14a、14b 一个机制), 不用改代码。
   去处有两种写法: 旧的 LANGSMITH_PROJECT, 新的"agent 地址" LANGSMITH_AGENT_ID + LANGSMITH_AGENT_ENVIRONMENT(local / development /
   staging / production 各是一个项目); 两种同时设置 SDK 直接报错。.env.dev 里 TRACING 一直是 false, 本任务只在自己的进程里打开,
   不影响其他 session
2. 一个调用只埋一次点: 同一次运行同时开 LangSmith 和 OpenInference(14b)会重复记录; 要同时发到两个后端, 用 SDK 的 replicas
3. Dataset(数据集: 输入 + 参考输出的样例)+ Experiment(实验: 一个版本的系统在数据集上跑一遍, 每条样例挂评估结果)。
   evaluate(target, data, evaluators) 是第 2 周 04e 的 experiment runner、第 16 周离线评估的托管版
4. Prompt 版本: push_prompt 每次产生一个 commit, pull_prompt("名字:commit") 拿到指定版本; 实验 metadata 里记下 commit,
   效果变差时按 commit 回滚(大纲原 §4 的任务)

=== 本任务不需要关心的 ===

- LangSmith 的在线评估规则、告警、标注队列: 界面上看一眼, 在线检查 14e 已经用自己的代码做过
- 付费功能、私有部署
- langsmith-skills 仓库: 已废弃(README 写明迁到 langchain-skills); 读过替代的 langchain-agent-tracing skill, 内容是接入的注意事项, 没有安装

=== 练习 ===

Part A trace(不花 token + 花一点): A1 ScriptedModel 跑 ReAct, LangSmith 里的 run 树和手写 tracer 的 span 一一对照;
       A2 SCNet-Max 跑 ReAct h04 和 13f 方案 B h03, 从 LangSmith 读回每个模型调用的 token, 和手写 tracer 比
Part B Dataset + Experiment: hard_tasks 8 题建成数据集(输入问题, 参考输出关键词); SCNet-Max ReAct 跑两个 prompt 版本,
       每版每题 2 次; 评估器: 关键词判分 + 14e 的 5 个检查
Part C Prompt 版本: system prompt 的 v1 / v2 推到 Prompt Hub, Part B 的两个实验各自按 commit 拉取; 记录 commit 和实验结果的对应
Part D SCNet-Max 在这批题上到顶时, 换本地 qwen3:4b-instruct 再比一次 v1 / v2

运行: python 14f_langsmith.py trace     (Part A)
      python 14f_langsmith.py experiment (Part B、C)
      python 14f_langsmith.py local      (Part D: 同样的 v1 / v2 换本地 qwen3:4b-instruct, 每题 2 次)
报告追加到 devenv_temp/test_results/week14/14f_langsmith.md

=== 实际完成情况(2026-12-11) ===

- 接入只改环境变量; LANGSMITH_PROJECT 和 agent 地址同时设置会报 EnvAddressError, .env.dev 里去掉了 PROJECT
- LangSmith 记下的 run 数、模型调用、prompt token 和手写 tracer 完全一致(ReAct 18 / 18、方案 B 52 / 52 和另一次 120 / 120)
- Dataset + 两个 prompt 版本(Prompt Hub 按 commit 拉取)+ Experiment: SCNet 上 v1 / v2 都 16/16(到顶);
  本地 qwen3:4b 上 v1 12/16、v2 11/16, 差 1 次, 不能下结论
- 一次检查报警背后另有一个错: 回答把被修改的方法本身列成"推测多出的", 关键词判分查不出多写的错误项
- evaluate() 自动把 git 信息(含作者邮箱)写进实验 metadata
- LangSmith 平台报告 list_runs 用到将停用的 POST /runs/query, 已按迁移指南改成 client.runs.query(异步、项目 UUID、显式 min_start_time)
- 本地模型的两个实验 metadata 里 model 记错成 SCNet(脚本 bug, 已修), LangSmith 上的记录没改
- 详见 docs/notes.md §7

=== 提示 ===

- 读回 trace 用 client.runs.query(SmithDB 新接口, 替代 2027-02-15 停用的 list_runs): 异步、要传项目 UUID、
  只返回 selects 里的字段、不传 min_start_time 默认只查最近一天; 同步脚本里所有读回放在一次 asyncio.run() 里
- 实验的运行进各自的实验项目, 不进 ai-engineer-journey-local
"""

import asyncio
import importlib
import os
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

os.environ["LANGSMITH_TRACING"] = (
    "true"  # this process only; .env.dev keeps it false for other sessions
)

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tracers.langchain import wait_for_all_tracers
from langsmith import Client

from framework.free_models import ensure_quota
from framework.lc import chat_model
from framework.tracing import SpanTracer
from week12_agent_mcp import codebase_tools as ct
from week12_agent_mcp.adapters import ScriptedModel, to_langchain
from week13_langgraph.hard_tasks import build_hard_tasks, grade_hard
from week13_langgraph.react_graph import DOCS_RERANKER, build_react_graph
from week14_observability.trace_checks import CHECKS, run_checks

w12a = importlib.import_module("week12_agent_mcp.12a_create_agent")
w13e = importlib.import_module("week13_langgraph.13e_plan_execute")
w13f = importlib.import_module("week13_langgraph.13f_multi_agent")
w14c = importlib.import_module("week14_observability.14c_trace_debugging")
ct.DOCS_RERANKER = DOCS_RERANKER

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week14"
REPORT_PATH = RESULTS_DIR / "14f_langsmith.md"
MODEL = "scnet/SCNet-Max"
LOCAL_PROJECT = (
    "ai-engineer-journey-local"  # tracer_session_name of the agent's LOCAL environment
)
DATASET = "httpx-hard-tasks"
PROMPT = "httpx-codebase-assistant"
REPETITIONS = 2
PROMPT_V2_RULE = (
    '\n6. 影响范围、调用链这类问题, 回答里的每个方法名都要出现在本轮的工具结果里; 工具返回过"不存在"的名字不要再用。'
    '\n7. 问题有多个小问(比如"确认的有哪些"和"推测的又多出哪些"), 每个小问都要单独回答。'
)

client = Client()


def _call(name, args, i=0):
    return {"name": name, "args": args, "id": f"call_{i}", "type": "tool_call"}


async def _read_back(tags: list[str], since: datetime) -> dict[str, list]:
    """For each tag: the runs of the trace whose root carries it, read with the SmithDB runs query.

    runs.query (replaces the deprecated list_runs, which stops working on 2027-02-15) is async, takes project UUIDs
    instead of a name, returns only the selected fields, and searches the last day unless min_start_time is given.
    Runs arrive a few seconds after the trace ends, so poll until every run has an end time."""
    project_id = str(client.read_project(project_name=LOCAL_PROJECT).id)
    found = {}
    for tag in tags:
        trace_id, runs = None, []
        for _ in range(15):
            if trace_id is None:
                async for root in client.runs.query(
                    project_ids=[project_id],
                    is_root=True,
                    filter=f'has(tags, "{tag}")',
                    min_start_time=since,
                    selects=["ID", "TRACE_ID"],
                    page_size=1,
                ):
                    trace_id = str(root.trace_id)
                    break
            if trace_id is not None:
                runs = [
                    r
                    async for r in client.runs.query(
                        project_ids=[project_id],
                        trace_id=trace_id,
                        min_start_time=since,
                        selects=["ID", "RUN_TYPE", "END_TIME", "PROMPT_TOKENS"],
                    )
                ]
                if runs and all(r.end_time for r in runs):
                    break
            await asyncio.sleep(3)
        if trace_id is None:
            raise RuntimeError(f"no root run tagged {tag} in {LOCAL_PROJECT}")
        found[tag] = (trace_id, runs)
    return found


# ---------- Part A ----------
def part_a(lines):
    lines += ["## Part A: LangSmith run trees vs the hand tracer", ""]
    since = datetime.now(UTC) - timedelta(minutes=5)
    stamp = since.strftime("%H%M%S")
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
    executed = []  # (label, tag, hand tracer)
    hand = SpanTracer()
    tag = f"14f-a1-{stamp}"
    build_react_graph(
        model, to_langchain(["find_symbol", "get_callers"]), system_prompt="s"
    ).invoke(
        {"messages": [HumanMessage("who calls Client.send")]},
        {"callbacks": [hand], "tags": [tag], "run_name": "14f-a1"},
    )
    executed.append(("scripted ReAct", tag, hand))

    tasks = {t["id"]: t for t in build_hard_tasks()}
    ensure_quota({MODEL: 80_000}, margin=1.5)
    for design, tid in [("react", "h04"), ("team_B", "h03")]:
        hand = SpanTracer()
        tag = f"14f-a2-{design}-{stamp}"
        config = {"callbacks": [hand], "tags": [tag], "run_name": f"14f-{design}-{tid}"}
        llm = chat_model(MODEL, thinking=False)
        if design == "react":
            build_react_graph(
                llm,
                to_langchain(),
                system_prompt=w12a.SYSTEM,
                max_model_calls=w13e.REACT_MAX_CALLS,
            ).invoke({"messages": [HumanMessage(tasks[tid]["question"])]}, config)
        else:
            w13f.build_team(llm, to_langchain(), False, [], []).invoke(
                {
                    "question": tasks[tid]["question"],
                    "draft": "",
                    "verdict": "",
                    "rounds": 0,
                    "history": [],
                },
                config,
            )
        executed.append((f"{design} {tid}", tag, hand))

    wait_for_all_tracers()
    found = asyncio.run(
        _read_back([t for _, t, _ in executed], since)
    )  # one event loop for all reads
    lines += [
        "| run | hand llm spans | LangSmith llm runs | hand input tok | LangSmith prompt_tokens | hand spans | LangSmith runs | hand kinds | LangSmith run types | trace |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for label, tag, hand in executed:
        trace_id, runs = found[tag]
        ls_llm = [r for r in runs if str(r.run_type).lower() == "llm"]
        hand_llm = [s for s in hand.spans.values() if s.kind == "llm"]
        lines.append(
            f"| {label} | {len(hand_llm)} | {len(ls_llm)} | {sum(s.input_tokens for s in hand_llm)} | "
            f"{sum(r.prompt_tokens or 0 for r in ls_llm)} | {len(hand.spans)} | {len(runs)} | "
            f"{dict(Counter(s.kind for s in hand.spans.values()))} | {dict(Counter(str(r.run_type).lower() for r in runs))} | {trace_id} |"
        )
    lines.append("")


# ---------- Part B / C ----------
def ensure_dataset():
    if client.has_dataset(dataset_name=DATASET):
        return client.read_dataset(dataset_name=DATASET)
    ds = client.create_dataset(
        DATASET,
        description="13e hard_tasks: 8 multi-step change-impact questions on httpx 0.29.0",
    )
    client.create_examples(
        dataset_id=ds.id,
        examples=[
            {
                "inputs": {"question": t["question"]},
                "outputs": {
                    "keywords": [
                        list(k) if isinstance(k, tuple) else k for k in t["keywords"]
                    ]
                },
                "metadata": {
                    "task": t["id"],
                    "kind": t["kind"],
                    "ordered": bool(t.get("ordered")),
                },
            }
            for t in build_hard_tasks()
        ],
    )
    return ds


def push_prompts():
    """v1 = the week 12 system prompt, v2 = v1 + two rules aimed at the failures seen in 14c / 14e. Returns commit hashes."""
    commits = {}
    for version, text in [("v1", w12a.SYSTEM), ("v2", w12a.SYSTEM + PROMPT_V2_RULE)]:
        url = client.push_prompt(
            PROMPT,
            object=ChatPromptTemplate.from_messages([("system", text)]),
            description="system prompt of the httpx codebase ReAct agent (week 12 12a, week 14 14f)",
            commit_description=version,
        )
        commits[version] = url.split("?")[0].rstrip("/").split("/")[-1].split(":")[-1]
    return commits


def make_target(system_prompt, model=MODEL):
    extra = {"num_ctx": 16_384} if ":" in model and "/" not in model else {}

    def target(inputs: dict) -> dict:
        hand = SpanTracer(max_chars=50_000)
        graph = build_react_graph(
            chat_model(model, thinking=False, **extra),
            to_langchain(),
            system_prompt=system_prompt,
            max_model_calls=w13e.REACT_MAX_CALLS,
        )
        out = graph.invoke(
            {"messages": [HumanMessage(inputs["question"])]}, {"callbacks": [hand]}
        )
        answer = (
            out["messages"][-1].content if not out["messages"][-1].tool_calls else ""
        )
        spans = [w14c._span_dict(hand, s) for s in hand.spans.values()]
        return {
            "answer": answer,
            "tool_calls": sum(1 for s in spans if s["kind"] == "tool"),
            "checks": {k: ok for k, (ok, _) in run_checks(answer, spans).items()},
        }

    return target


def correct(outputs: dict, reference_outputs: dict) -> dict:
    task = {
        "keywords": [
            tuple(k) if isinstance(k, list) else k
            for k in reference_outputs["keywords"]
        ]
    }
    return {
        "key": "correct",
        "score": int(grade_hard(task, outputs["answer"], outputs["tool_calls"])),
    }


def _check_evaluator(name):
    def evaluator(outputs: dict) -> dict:
        return {"key": name, "score": int(outputs["checks"][name])}

    evaluator.__name__ = name
    return evaluator


LOCAL_MODEL = "qwen3:4b-instruct-2507-q4_K_M"


def part_b(lines, model=MODEL, repetitions=REPETITIONS):
    """model=LOCAL_MODEL is Part D: SCNet-Max is at the ceiling on these tasks, so v1 / v2 are compared on a weak model."""
    ds = ensure_dataset()
    commits = push_prompts()
    if "/" in model:
        ensure_quota({model: 8_000 * 8 * repetitions * 2}, margin=1.5)
    lines += [
        f"## Part B / C: Dataset + Experiments, system prompt v1 vs v2 from the Prompt Hub ({model}, {repetitions} runs per task)",
        "",
        f"- dataset {DATASET} ({ds.id}), prompt {PROMPT} commits {commits}",
        "",
    ]
    evaluators = [correct, *[_check_evaluator(n) for n in CHECKS]]
    summary = {}
    for version, commit in commits.items():
        prompt = client.pull_prompt(f"{PROMPT}:{commit}")
        system = prompt.messages[0].prompt.template
        results = client.evaluate(
            make_target(system, model),
            data=DATASET,
            evaluators=evaluators,
            experiment_prefix=f"14f-react-{version}"
            + ("" if "/" in model else "-local"),
            metadata={
                "model": model,
                "prompt": f"{PROMPT}:{commit}",
                "prompt_version": version,
            },
            num_repetitions=repetitions,
            max_concurrency=2
            if "/" in model
            else 1,  # one local Ollama model at a time
        )
        scores = defaultdict(list)
        per_task = defaultdict(list)
        for row in results:
            task = row["example"].metadata["task"]
            for r in row["evaluation_results"]["results"]:
                scores[r.key].append(r.score)
                if r.key == "correct":
                    per_task[task].append(r.score)
        summary[version] = (results.experiment_name, scores, per_task)
    lines += [
        "| version | experiment | runs | " + " | ".join(["correct", *CHECKS]) + " |",
        "|---|---|---|" + "---|" * (len(CHECKS) + 1),
    ]
    for version, (name, scores, _) in summary.items():
        cells = [f"{sum(scores[k])}/{len(scores[k])}" for k in ["correct", *CHECKS]]
        lines.append(
            f"| {version} | {name} | {len(scores['correct'])} | "
            + " | ".join(cells)
            + " |"
        )
    lines += ["", "Correct per task (v1 / v2):", ""]
    v1, v2 = summary["v1"][2], summary["v2"][2]
    for task in sorted(v1):
        lines.append(f"- {task}: {v1[task]} / {v2[task]}")
    lines.append("")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "trace"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [f"# 14f LangSmith — {mode} ({datetime.now(UTC):%Y-%m-%d %H:%M} UTC)", ""]
    if mode == "local":
        part_b(lines, model=LOCAL_MODEL, repetitions=2)
    else:
        {"trace": part_a, "experiment": part_b}[mode](lines)
    wait_for_all_tracers()
    with REPORT_PATH.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()


# === 讲给我听(用自己的话回答, 参考答案在 docs/notes.md §7) ===
# 1. LangSmith、Phoenix、手写 tracer 记下的东西为什么基本一样? 它们接在哪里?
# 2. LANGSMITH_PROJECT 和 LANGSMITH_AGENT_ID 为什么不能同时设? 本任务为什么不把 .env.dev 里的 TRACING 改成 true?
# 3. Dataset + Experiment 和你第 2 周写的 run_experiment 对应关系是什么? 托管版多了什么?
# 4. 实验 metadata 里为什么要记 prompt 的 commit? v2 变差时你怎么回滚?
# 5. 这次 v1 / v2 的差别能下结论吗? 要下结论还缺什么?
