"""
第13周 - 任务 f: Multi-Agent A/B/C 对比 —— Single Agent / Orchestrator + Research / + Verifier, 决定北极星产品的架构

基于 13a 的 react_graph.py 和 13e 的 hard_tasks.py 扩展; 方案 A(Single Agent)直接用 13e 的 ReAct 记录(同题、同模型、同工具)。
北极星对齐(大纲第 13 周): Single-Agent 优先, 多 Agent 是否值得由数据决定(和 04b router 同一个思路)。

=== 本任务完成后你需要掌握的 ===

1. 常见的多 Agent 结构(小记 94179460 的五种: Router / Sequence / Supervisor / Hierarchical / Peer-to-Peer):
   - 13b 的 Router 工作流就是 Router; B、C 都是 Supervisor(Orchestrator-Worker: 一个协调者把子任务派给专门的 Agent)
   - C 多了一个 Generator-Verifier(生成者 - 校验者): 校验 Agent 拿着工具逐条核对草稿, 有问题就退回修改
2. 子 Agent 当工具(agent as a tool): Orchestrator 只有一个 research(instruction) 工具, 工具内部跑一个完整的 ReAct Agent;
   Orchestrator 看不到子 Agent 的工具调用过程, 只看到它最后的报告 —— 这就是"上下文交接(handoff)"的损失
3. 多 Agent 的代价: 每层 Agent 各自的 system prompt、各自的模型调用, 子 Agent 的报告要再被上一层读一遍; 延迟按串行的层数叠加
4. 评估指标(北极星对齐): 任务完成率、证据准确率(回答里引用的代码符号是否真的存在)、影响范围召回率、错误结论比例、延迟、token

=== 本任务不需要关心的 ===

- A2A(Agent-to-Agent 协议): 只作拓展阅读(小记 187136), 这里的 Agent 都在一个进程里
- Agent 之间的工具冲突与池化(小记 389696): 本项目的工具是进程内函数, search_docs 的索引有锁; 远程 MCP Server 的并发留到第 15 周
- Hierarchical / Peer-to-Peer: 只了解

=== 练习 ===

Part A 结构检查(ScriptedModel, 不花 token): B、C 两张图的节点和边; 子 Agent 的报告怎么回到 Orchestrator; C 的退回修改最多一次
Part B A/B/C 在 hard_tasks 的 8 道题上: SCNet-Max 各跑 2 次, 百炼 deepseek-v4.1-flash-1017 各跑 1 次(都关思考)
Part C 工具变弱(去掉 get_impact)时的 A/B/C: 13e Part C 的 5 道影响题, SCNet-Max 各跑 2 次
指标: 正确率、影响范围召回率(期望的方法名有几成出现)、证据准确率(回答里反引号中的代码符号有几个在 httpx 里查不到)、
      C 的校验器退回次数和退回后是否改对、模型调用、token、延迟

运行: python 13f_multi_agent.py offline   (Part A)
      python 13f_multi_agent.py pilot     (Part B, SCNet-Max 只跑 h02、h04)
      python 13f_multi_agent.py full      (Part B + C)
结果追加到 devenv_temp/test_results/week13/13f_multi_agent.md; 运行记录存在 13f_runs.json

=== 实际完成情况(2026-12-11) ===

- A(Single, 13e 的 ReAct)在 hard_tasks 上 SCNet 16/16、去掉 get_impact 后 9/10(第一版写的 10/10 来自 13e 的 bug, 见 notes §5.4), 是三种里最省的
- B(Orchestrator + 研究员): 15/16 和 9/10, prompt token 是 A 的 5.8 / 4.7 倍; 有 2 次回答里出现 httpx 里不存在的符号
  (Client._build_request、URL.__truediv__) —— 协调者只看到研究员的文字报告, 转述时把名字写错了
- C(+ 校验员): 16/16 和 10/10, token 是 A 的 17 / 18 倍、延迟约 12 / 8 倍; 校验员退回 19 次, 其中 15 次初稿按关键词已经是对的
  (抽看 3 条: 1 条是真的行号错误, 2 条是表述和范围的意见), 4 次初稿确实错、都改对了
- 百炼 deepseek-v4.1-flash-1017 只做了 2 道题的交叉验证(C 每题约 12 万 token, 额度不够跑全部), 方向一致
- 试跑和正式跑遇到: SCNet 并发时 429 限流(加入重试); 方舟 doubao-seed-2.1-lite 免费额度用完被暂停,
  search_docs 改成"有缓存用 doubao, 新查询用 SCNet-Max"(00 里 SCNet-Max 和它一样好)
- 证据检查(回答里反引号中的 httpx 符号是否存在)第一版误报很多(time.perf_counter、模块名、self._mounts 这类属性), 改了三次规则
- 结论(2026-12-11 修订): 这批窄题上, 固定的多 Agent 拓扑不提高正确率、只加成本; 校验交给确定性检查(符号存在、行号对得上)。
  第一版写成"北极星产品用 Single Agent", 太绝对 —— 广度型题、动态派生、写代码的 coder + reviewer 在 13g 补测, 修订后的架构结论见 docs/notes.md §7.6

=== 提示 ===

- 方案 A 的数字来自 13e_runs.json(react / react_noimpact), 同一批题、同一个模型、同样的工具和 system prompt
- 证据准确率只能查"有没有编出不存在的符号", 查不出"符号存在但关系说错了"; 后者靠关键词召回和人工抽查
"""

import importlib
import json
import re
import sys
import time
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Annotated

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import StructuredTool
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from framework.free_models import ensure_quota
from framework.lc import chat_model
from week12_agent_mcp import codebase_tools as ct
from week12_agent_mcp.adapters import ScriptedModel, to_langchain
from week13_langgraph.hard_tasks import build_hard_tasks, grade_hard, missing_keywords
from week13_langgraph.react_graph import DOCS_RERANKER, MODEL_RETRY, build_react_graph

w12a = importlib.import_module("week12_agent_mcp.12a_create_agent")
w13e = importlib.import_module("week13_langgraph.13e_plan_execute")
ct.DOCS_RERANKER = DOCS_RERANKER

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week13"
STORE_PATH = RESULTS_DIR / "13f_runs.json"
REPORT_PATH = RESULTS_DIR / "13f_multi_agent.md"
RUNS = {"scnet/SCNet-Max": 2, "deepseek-v4.1-flash-1017": 1}
# C costs ~120K tokens per task; the Bailian model's ~730K free quota only covered B + C on 2 of the 8 tasks (a first C batch was rerun to record the first drafts)
TASKS_BY_MODEL = {"deepseek-v4.1-flash-1017": ["h02", "h04"]}
C_MODEL, C_RUNS, C_TASKS = w13e.C_MODEL, w13e.C_RUNS, w13e.C_TASKS
NO_IMPACT = w13e.NO_IMPACT
ORCH_MAX_CALLS = 6
RESEARCH_MAX_CALLS = 8
VERIFY_MAX_CALLS = 8
EST_TOKENS = {"B": 45_000, "C": 120_000}  # pilot: B 18-66K, C 116-123K per task

ORCH_SYSTEM = (
    "你是 httpx 0.29.0 代码库问答的协调者(orchestrator)。你自己不能查代码和文档, 只能用 research 工具把调查任务交给研究员。\n"
    "规则:\n"
    "1. 每次交代一个清楚的调查任务(查什么函数、几跳、算不算推测的调用、要不要查文档); 互相独立的任务可以一次发多个。\n"
    "2. 结论只依据研究员报告里的结果, 不要凭记忆补充; 报告不够就再派任务。\n"
    "3. 调用关系要区分 confirmed 和 inferred; 用中文回答, 先给结论, 代码标识符保持原样。"
)
RESEARCH_SYSTEM = w12a.SYSTEM + (
    "\n6. 你是研究员, 只负责完成协调者交代的调查任务: 用工具查证, 然后报告结果, 保留完整限定名、跳数、confirmed / inferred 标注和出处。"
)
VERIFY_SYSTEM = w12a.SYSTEM + (
    "\n6. 你是校验员。给你一个问题和一份草稿回答, 用工具逐条核对草稿里的事实(方法名、调用关系、跳数、confirmed / inferred、文档说法), "
    "也检查有没有漏掉问题要求的部分。不要重写回答。"
    "\n7. 最后一行必须是 VERDICT: OK 或 VERDICT: PROBLEMS; 是 PROBLEMS 时, 在这一行之前逐条列出错在哪里、正确的是什么(附工具证据)。"
)


class ResearchArgs(BaseModel):
    instruction: str = Field(
        description="交给研究员的调查任务, 一句到几句话, 写清楚要查什么"
    )


def research_tool(llm, tools, stats_sink: list):
    agent = build_react_graph(
        llm, tools, system_prompt=RESEARCH_SYSTEM, max_model_calls=RESEARCH_MAX_CALLS
    )

    def research(instruction: str) -> str:
        out = agent.invoke({"messages": [HumanMessage(instruction)]})
        ai = [m for m in out["messages"] if isinstance(m, AIMessage)]
        stats_sink.extend(c["name"] for m in ai for c in m.tool_calls)
        return json.dumps(
            {"ok": True, "report": ai[-1].content if ai else ""}, ensure_ascii=False
        )

    return StructuredTool.from_function(
        research,
        name="research",
        description="把一个调查任务交给研究员(他能查 httpx 源码、调用图和文档), 返回研究员的报告。",
        args_schema=ResearchArgs,
    )


class TeamState(TypedDict):
    question: str
    draft: str
    verdict: str
    rounds: int
    history: Annotated[list[dict], lambda a, b: a + b]


def build_team(llm, tools, verify: bool, research_calls: list, verifier_calls: list):
    orchestrator = build_react_graph(
        llm,
        [research_tool(llm, tools, research_calls)],
        system_prompt=ORCH_SYSTEM,
        max_model_calls=ORCH_MAX_CALLS,
    )
    verifier = build_react_graph(
        llm, tools, system_prompt=VERIFY_SYSTEM, max_model_calls=VERIFY_MAX_CALLS
    )

    def orchestrate(state: TeamState):
        prompt = state["question"]
        if state.get("verdict"):
            prompt += (
                f"\n\n你上一版的回答:\n{state['draft']}\n\n校验员发现的问题:\n{state['verdict']}\n\n"
                "请按校验员的意见核实(需要时再派研究员)并给出修改后的完整回答。"
            )
        out = orchestrator.invoke({"messages": [HumanMessage(prompt)]})
        ai = [m for m in out["messages"] if isinstance(m, AIMessage)]
        return {
            "draft": ai[-1].content if ai and not ai[-1].tool_calls else "",
            "rounds": state.get("rounds", 0) + 1,
            "history": [
                {
                    "role": "orchestrator",
                    "research_requests": sum(len(m.tool_calls) for m in ai),
                    "draft": ai[-1].content if ai and not ai[-1].tool_calls else "",
                }
            ],
        }

    def check(state: TeamState):
        out = verifier.invoke(
            {
                "messages": [
                    HumanMessage(
                        f"问题: {state['question']}\n\n草稿回答:\n{state['draft']}"
                    )
                ]
            }
        )
        ai = [m for m in out["messages"] if isinstance(m, AIMessage)]
        verifier_calls.extend(c["name"] for m in ai for c in m.tool_calls)
        report = ai[-1].content if ai else ""
        ok = "VERDICT: OK" in report.upper().replace("：", ": ")
        return {
            "verdict": "" if ok else report,
            "history": [{"role": "verifier", "ok": ok, "report": report[:1500]}],
        }

    def after_check(state: TeamState):
        # at most one revision: the second draft is final whatever the verifier would say
        return END if not state["verdict"] or state["rounds"] >= 2 else "orchestrate"

    g = StateGraph(TeamState)
    g.add_node("orchestrate", orchestrate)
    g.add_edge(START, "orchestrate")
    if verify:
        g.add_node("check", check, retry_policy=MODEL_RETRY)
        g.add_edge("orchestrate", "check")
        g.add_conditional_edges("check", after_check, ["orchestrate", END])
    else:
        g.add_edge("orchestrate", END)
    return g.compile()


# ---------- metrics ----------
_PYTHON_ATTRS = frozenset(dir(type)) - frozenset(dir(object)) | {
    "__dict__",
    "__class__",
    "__module__",
}
_SYMBOL_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_.]*)(?:\(\))?`")


@cache
def _identifiers() -> frozenset[str]:
    """Every identifier in the httpx source (attributes like self._mounts are not definitions)."""
    words = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
    return frozenset(
        w for d in ct._graph().defs.values() for w in words.findall(d.source)
    )


def unknown_symbols(answer: str) -> list[str]:
    """httpx-looking names in backticks that the call graph does not know (fabricated or misspelled).

    Only checked: names starting with httpx., names whose first part is an httpx class (Client.xxx), and bare _private names.
    Stdlib / third-party names (time.perf_counter, httpcore.ConnectionPool), modules and file names are skipped:
    the first audit flagged those, they are not evidence errors."""
    graph = ct._graph()
    qualnames = set(graph.defs) | set(graph.classes)
    tails = {q.rsplit(".", 1)[-1] for q in qualnames}
    classes = {q.rsplit(".", 1)[-1]: q for q in graph.classes}
    modules = {q.rsplit(".", 1)[0] for q in qualnames} | {
        q.split(".")[1] for q in qualnames if "." in q
    }
    bad = []
    for name in dict.fromkeys(_SYMBOL_RE.findall(answer)):
        parts = name.split(".")
        if parts[0] == "httpx" and len(parts) == 3 and parts[1] in classes:
            parts = parts[1:]  # public alias with a member: httpx.URL.join -> URL.join
        if name in _PYTHON_ATTRS:
            continue  # __bases__, __class__, ...: Python's own attributes, not httpx code
        if parts[0] == "httpx":
            ok = (
                name in qualnames
                or any(
                    q.startswith(name + ".") for q in qualnames
                )  # a module such as httpx._client
                or (
                    len(parts) == 2 and parts[1] in tails
                )  # public alias such as httpx.Client
            )
        elif parts[0] in classes and len(parts) == 2:
            ok = (
                graph.lookup_method(classes[parts[0]], parts[1]) is not None
                or parts[1] in tails
                or (
                    parts[1].isupper() and parts[1] in _identifiers()
                )  # enum members: ClientState.CLOSED
            )
        elif len(parts) == 1 and name.startswith("_"):
            ok = name in tails or name in modules or name in _identifiers()
        else:
            continue
        if not ok:
            bad.append(name)
    return bad


def recall(task, answer) -> float:
    keys = task["keywords"]
    return (len(keys) - len(missing_keywords(task, answer))) / len(keys)


# ---------- Part A ----------
def _call(name, args, i=0):
    return {"name": name, "args": args, "id": f"call_{i}", "type": "tool_call"}


def part_a(lines):
    lines += ["## Part A: team graphs (scripted)", ""]
    script = [
        AIMessage(
            "",
            tool_calls=[
                _call("research", {"instruction": "查 Client.send 的直接调用者"}, 0)
            ],
        ),
        AIMessage("", tool_calls=[_call("find_symbol", {"name": "Client.send"}, 1)]),
        AIMessage("研究员报告: Client.request, Client.stream"),
        AIMessage("草稿: request 和 stream"),
        AIMessage("核对过了。\nVERDICT: PROBLEMS\n漏了 inferred 的调用者"),
        AIMessage(
            "",
            tool_calls=[_call("research", {"instruction": "补查 inferred 调用者"}, 2)],
        ),
        AIMessage("研究员: 还有 auth_flow"),
        AIMessage("修改稿: request、stream, 推测: auth_flow"),
        AIMessage("VERDICT: PROBLEMS\n还是不对"),
    ]
    research_calls, verifier_calls = [], []
    model = ScriptedModel(messages=iter(script))
    team = build_team(
        model, to_langchain(["find_symbol"]), True, research_calls, verifier_calls
    )
    out = team.invoke(
        {
            "question": "who calls Client.send",
            "draft": "",
            "verdict": "",
            "rounds": 0,
            "history": [],
        }
    )
    lines += [
        f"- C graph: nodes {sorted(team.get_graph().nodes)}, edges {sorted((e.source, e.target) for e in team.get_graph().edges)}",
        f"- scripted run: rounds={out['rounds']}, final draft={out['draft']!r}, history roles={[h['role'] for h in out['history']]}",
        f"- research agent tool calls (invisible to the orchestrator): {research_calls}",
        "- the verifier rejected twice, the graph stopped after one revision (rounds=2)",
        "",
    ]


# ---------- Part B / C ----------
def run_team(design, model, task, tools):
    llm = chat_model(model, thinking=False)
    stats = w13e.CallStats()
    research_calls, verifier_calls = [], []
    team = build_team(llm, tools, design == "C", research_calls, verifier_calls)
    start = time.perf_counter()
    out = team.invoke(
        {
            "question": task["question"],
            "draft": "",
            "verdict": "",
            "rounds": 0,
            "history": [],
        },
        {"callbacks": [stats]},
    )
    verifier = [h for h in out["history"] if h["role"] == "verifier"]
    return {
        "answer": out["draft"],
        "tool_calls": research_calls + verifier_calls,
        "research_tool_calls": research_calls,
        "verifier_tool_calls": verifier_calls,
        "research_requests": sum(h.get("research_requests", 0) for h in out["history"]),
        "rounds": out["rounds"],
        "verifier": verifier,
        "history": out["history"],
        "model_calls": stats.calls,
        "prompt_tokens": stats.input_tokens,
        "completion_tokens": stats.output_tokens,
        "seconds": round(time.perf_counter() - start, 1),
        "model": model,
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


def run_jobs(store, jobs):
    if not jobs:
        return
    estimates = {}
    for design, model, *_ in jobs:
        estimates[model] = estimates.get(model, 0) + EST_TOKENS[design]
    ensure_quota(estimates, margin=1.3)
    for design, model, task, n, suffix in jobs:
        tools = to_langchain(NO_IMPACT) if suffix else to_langchain()
        print(f"== {design}{suffix} {model} {task['id']} run {n}")
        try:
            record = run_team(design, model, task, tools)
        except Exception as e:  # noqa: BLE001 - keep the batch going
            record = {"error": f"{type(e).__name__}: {str(e)[:300]}", "model": model}
        store[f"{design}{suffix}:{model}:{task['id']}:{n}"] = record
        save_store(store)
        if "error" not in record:
            print(
                f"   -> correct={grade_hard(task, record['answer'], len(record['tool_calls']))} rounds={record['rounds']} "
                f"calls={record['model_calls']} tok={record['prompt_tokens']} unknown={unknown_symbols(record['answer'])}"
            )


def table(lines, title, rows, tasks):
    lines += [
        title,
        "",
        "| model | design | correct | recall | answers with unknown symbols | verifier rejected → fixed / broke | model calls | tool calls | prompt tok | out tok | seconds (mean) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for model, design, recs in rows:
        good = [(t, x) for t, x in recs if x and "error" not in x]
        ok = sum(grade_hard(t, x["answer"], len(x["tool_calls"])) for t, x in good)
        rec = sum(recall(t, x["answer"]) for t, x in good) / max(len(good), 1)
        bad = sum(1 for _, x in good if unknown_symbols(x["answer"]))
        if design.startswith("C"):
            rejected = [(t, x) for t, x in good if x["rounds"] > 1]
            first_ok = sum(
                1
                for t, x in rejected
                if grade_hard(t, x["history"][0]["draft"], len(x["tool_calls"]))
            )
            fixed = sum(
                1
                for t, x in rejected
                if grade_hard(t, x["answer"], len(x["tool_calls"]))
            )
            verdict = f"rejected {len(rejected)} (first draft already correct {first_ok}) → correct after revision {fixed}"
        else:
            verdict = "-"
        errors = len(recs) - len(good)
        lines.append(
            f"| {model} | {design} | {ok}/{len(recs)}{f' ({errors} errors)' if errors else ''} | {rec:.2f} | {bad}/{len(good)} | {verdict} | "
            f"{sum(x['model_calls'] for _, x in good)} | {sum(len(x['tool_calls']) for _, x in good)} | "
            f"{sum(x['prompt_tokens'] for _, x in good)} | {sum(x['completion_tokens'] for _, x in good)} | "
            f"{sum(x['seconds'] for _, x in good) / max(len(good), 1):.0f} |"
        )
    lines.append("")


def part_b(lines, pilot):
    store = load_store()
    e_store = w13e.load_store()
    tasks = build_hard_tasks()
    runs = RUNS
    if pilot:
        tasks = [t for t in tasks if t["id"] in ("h02", "h04")]
        runs = {"scnet/SCNet-Max": 1}

    def tasks_of(m):
        ids = TASKS_BY_MODEL.get(m)
        return [t for t in tasks if ids is None or t["id"] in ids]

    jobs = [
        (d, m, t, n, "")
        for m, r in runs.items()
        for d in ("B", "C")
        for t in tasks_of(m)
        for n in range(1, r + 1)
        if f"{d}:{m}:{t['id']}:{n}" not in store
    ]
    run_jobs(store, jobs)
    rows = []
    for m, r in runs.items():
        rows.append(
            (
                m,
                "A single (13e react)",
                [
                    (t, e_store.get(f"react:{m}:{t['id']}:{n}"))
                    for t in tasks_of(m)
                    for n in range(1, r + 1)
                ],
            )
        )
        for d in ("B", "C"):
            label = {"B": "B orchestrator + research", "C": "C + verifier"}[d]
            rows.append(
                (
                    m,
                    label,
                    [
                        (t, store.get(f"{d}:{m}:{t['id']}:{n}"))
                        for t in tasks_of(m)
                        for n in range(1, r + 1)
                    ],
                )
            )
    table(
        lines,
        "## Part B: A / B / C on hard_tasks" + (" (pilot)" if pilot else ""),
        rows,
        tasks,
    )
    details(lines, store, tasks, runs, "")


def part_c(lines):
    store = load_store()
    e_store = w13e.load_store()
    tasks = [t for t in build_hard_tasks() if t["id"] in C_TASKS]
    jobs = [
        (d, C_MODEL, t, n, "_noimpact")
        for d in ("B", "C")
        for t in tasks
        for n in range(1, C_RUNS + 1)
        if f"{d}_noimpact:{C_MODEL}:{t['id']}:{n}" not in store
    ]
    run_jobs(store, jobs)
    rows = [
        (
            C_MODEL,
            "A single (13e react_noimpact)",
            [
                (t, e_store.get(f"react_noimpact:{C_MODEL}:{t['id']}:{n}"))
                for t in tasks
                for n in range(1, C_RUNS + 1)
            ],
        ),
        (
            C_MODEL,
            "B orchestrator + research",
            [
                (t, store.get(f"B_noimpact:{C_MODEL}:{t['id']}:{n}"))
                for t in tasks
                for n in range(1, C_RUNS + 1)
            ],
        ),
        (
            C_MODEL,
            "C + verifier",
            [
                (t, store.get(f"C_noimpact:{C_MODEL}:{t['id']}:{n}"))
                for t in tasks
                for n in range(1, C_RUNS + 1)
            ],
        ),
    ]
    table(
        lines,
        f"## Part C: without get_impact ({C_MODEL}, tasks {C_TASKS})",
        rows,
        tasks,
    )
    details(lines, store, tasks, {C_MODEL: C_RUNS}, "_noimpact")


def details(lines, store, tasks, runs, suffix):
    lines += ["Per task:", ""]
    for t in tasks:
        for m, r in runs.items():
            for d in ("B", "C"):
                for n in range(1, r + 1):
                    x = store.get(f"{d}{suffix}:{m}:{t['id']}:{n}")
                    if not x:
                        continue
                    if "error" in x:
                        lines.append(
                            f"- {t['id']} {m} {d}{suffix} r{n}: ERROR {x['error'][:150]}"
                        )
                        continue
                    verdicts = [
                        ("OK" if v["ok"] else "PROBLEMS") for v in x["verifier"]
                    ]
                    lines.append(
                        f"- {t['id']} {m} {d}{suffix} r{n}: {'Y' if grade_hard(t, x['answer'], len(x['tool_calls'])) else 'N'} "
                        f"missing={missing_keywords(t, x['answer'])} unknown={unknown_symbols(x['answer'])} "
                        f"verdicts={verdicts} research={x['research_requests']} answer={x['answer'][:120]!r}"
                    )
    lines.append("")


def evidence_audit(lines):
    """The unknown-symbol check on every 13e record too, so A has the same evidence metric."""
    e_store = w13e.load_store()
    lines += ["## Evidence audit of 13e records (unknown symbols in backticks)", ""]
    for design in ("react", "plan_execute", "react_noimpact", "plan_execute_noimpact"):
        recs = [
            (k, v)
            for k, v in e_store.items()
            if k.startswith(design + ":") and "error" not in v
        ]
        flagged = [(k, unknown_symbols(v["answer"])) for k, v in recs]
        flagged = [(k, u) for k, u in flagged if u]
        lines.append(
            f"- {design}: {len(flagged)}/{len(recs)} answers with unknown symbols {flagged[:6]}"
        )
    lines.append("")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "offline"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [f"# 13f multi-agent — {mode} ({datetime.now(UTC):%Y-%m-%d %H:%M} UTC)", ""]
    if mode == "offline":
        part_a(lines)
        evidence_audit(lines)
    elif mode == "pilot":
        part_b(lines, pilot=True)
    else:
        part_b(lines, pilot=False)
        part_c(lines)
        evidence_audit(lines)
    with REPORT_PATH.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()


# === 讲给我听(用自己的话回答, 参考答案在 docs/notes.md §6) ===
# 1. B 方案里 Orchestrator 看得到研究员调用了哪些工具吗? 这对"证据引用"有什么影响?
# 2. C 的校验员和 13b 的"升级到 Agent"、第 4 周的校验重试有什么相同和不同?
# 3. 为什么 C 的退回修改要设上限? 校验员自己错了会怎样?
# 4. "证据准确率"这里只查了符号是否存在, 它查不出什么错误? 还需要什么补充?
# 5. 北极星产品最终采用哪种架构? 用 Part B / C 的哪几个数字支持你的结论?
