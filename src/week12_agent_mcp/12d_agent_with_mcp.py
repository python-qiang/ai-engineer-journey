"""
第12周 - 任务 d: Agent 通过 MCP 同时使用两个 Server(自己的代码库 server + 官方 git server), 高风险工具人工审批

基于 12a 的 create_agent 和 12c 的 codebase_server.py 扩展。第二个 server 用官方的 mcp-server-git
(modelcontextprotocol/servers 仓库里的 Python 参考实现, pipenv dev 依赖 2026.8.18 —— 更新的版本要求 mcp>=2.3, 和本项目的 1.30 冲突)。
原计划的 filesystem server 是 npm 包, 公司 npm 源(Artifactory)里没有, 不去公网 npm 下载。

场景(北极星产品的第一个完整闭环): 开发者在 httpx 的一份副本里改了代码、还没提交 ——
agent 用 git server 看改动(git diff), 用代码库 server 找出改动落在哪些函数、沿调用图分析影响, 最后用 save_report 保存报告(要人工批准)。

=== 本任务完成后你需要掌握的 ===

1. langchain-mcp-adapters: MultiServerMCPClient 配置多个 server(stdio / HTTP), 把 MCP 工具转换成 LangChain 工具交给 create_agent;
   MCP 的 isError 结果默认变成 status=error 的 ToolMessage(12a 里要自己加 ToolErrorMiddleware 的事, 这里适配器做了)
2. 会话生命周期: client.get_tools() 拿到的工具每调用一次就新建一个会话(stdio 就是新起一个进程); 用 client.session(name) 保持一个会话复用
3. 工具来源多了, 信任边界(trust boundary)也多了:
   - 只把需要的工具交给模型(allowlist, 允许清单): git server 有 git_commit / git_reset / git_checkout 等写操作, 这个场景只需要读
   - server 端的限制才是真的限制: git server 用 --repository 限定仓库, 传别的路径会被拒绝
   - 有副作用的工具要人工审批: HumanInTheLoopMiddleware(interrupt_on=...) + checkpointer, agent 在调用前暂停, 人选 approve / edit / reject / respond
4. MCP vs 直接 function calling: 同一组业务函数, 走 MCP 多的是进程间通信和协议开销, 换来的是工具和 agent 解耦、可以复用别人的 server

=== 本任务不需要关心的 ===

- 恶意 server、工具描述投毒、工具结果里的注入 -> 12e
- 审批状态的持久化(进程重启后接着审批)-> 第 13 / 15 周(这里用 InMemorySaver)
- MCP 的 sampling / elicitation -> 只了解概念

=== 练习 ===

Part A 会话开销(不调用模型): 同一个工具连调 5 次, 默认的"每次新会话" vs 一个持久会话, 比耗时
Part B MCP vs 直接调用: 12a 的 4 道题(t01 / t02 / t04 / t07)改成通过 MCP 调用代码库工具, kimi-k3.1-pro, 和 12a 的 create_agent 结果比答案、token、耗时
Part C 变更影响分析闭环: 两个 server + 人工审批。第一次 save_report 拒绝("标题里加上日期 2026-12-10"), 第二次批准;
       判分: 找出两处改动所在的函数、_merge_url 的确认影响范围、报告文件存在且标题带日期
Part D 最小权限(不调用模型): git server 的全部工具 vs 交给模型的 allowlist; 直接调用 git_status 传一个仓库外的路径

运行: python 12d_agent_with_mcp.py
结果追加到 devenv_temp/test_results/week12/12d_agent_mcp.md; agent 运行记录存在同目录的 12d_runs.json(重跑不再花钱)

=== 实际完成情况(2026-12-10) ===

- 每次调用新建会话 5 次 7.88 s, 一个会话复用 0.16 s(每次新会话 ~1.6 s, 都是起进程和建调用图)
- 4 道 12a 题走 MCP 也都对; token 差别来自模型多调或少调工具, 协议本身每次调用只多 ~30 ms
- 变更影响闭环: git_status -> git_diff -> 按行号对函数 -> get_impact -> save_report; 两处改动都找到了, raise_for_status 库内无调用者时
  模型说明"覆盖不到仓库外的使用方"; 第一次保存被拒绝后按理由改了标题, 第二次批准
- git server 12 个工具只给模型 5 个只读的; 传仓库外路径被 server 拒绝
- 详见 docs/notes.md §4

=== 提示 ===

- 改动的副本在 devenv_temp/references/repos/httpx-0.29.0-change/(第一次运行时从原 clone 复制再改两处), 原 clone 不动 ——
  调用图仍然建在原 clone 上, 这正好是"改之前谁调用了它"
- git diff 的 hunk 头对缩进的方法通常显示不出函数名, 要靠行号去对 find_symbol / read_source 的位置
- 人工审批的中断在 invoke 结果的 "__interrupt__" 里; 用 Command(resume={"decisions": [...]}) 继续, 要带同一个 thread_id
"""

import asyncio
import importlib.util
import json
import os
import shutil
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from langchain.agents import create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
)
from langchain_core.messages import AIMessage, HumanMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from framework.free_models import ensure_quota
from framework.lc import chat_model
from week12_agent_mcp import codebase_tools as ct

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week12"
STORE_PATH = RESULTS_DIR / "12d_runs.json"
REPORT_PATH = RESULTS_DIR / "12d_agent_mcp.md"
RUNS_12A = RESULTS_DIR / "12a_runs.json"
SERVER = Path(__file__).resolve().parent / "codebase_server.py"
CHANGE_REPO = ct.ensure_repo().parent / "httpx-0.29.0-change"
REPORT_DIR = ROOT / "devenv_temp" / "reports"
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
MODEL = "kimi-k3.1-pro"
MAX_MODEL_CALLS = 12
GIT_ALLOWLIST = ["git_status", "git_diff_unstaged", "git_diff", "git_log", "git_show"]
DATE = "2026-12-10"

EDITS = [
    (
        "httpx/_client.py",
        'merge_raw_path = self.base_url.raw_path + merge_url.raw_path.lstrip(b"/")',
        'merge_raw_path = self.base_url.raw_path + merge_url.raw_path.lstrip(b"/").rstrip(b"/")',
    ),
    (
        "httpx/_models.py",
        "        if self.is_success:\n",
        "        if self.is_success or self.is_redirect:\n",
    ),
]

CONNECTIONS = {
    "codebase": {
        "transport": "stdio",
        "command": sys.executable,
        "args": [str(SERVER)],
        "env": ENV,
    },
    "git": {
        "transport": "stdio",
        "command": sys.executable,
        "args": ["-m", "mcp_server_git", "--repository", str(CHANGE_REPO)],
        "env": ENV,
    },
}

SYSTEM_IMPACT = (
    "你是 httpx 0.29.0 代码库的变更影响分析助手。\n"
    f"开发者的工作区是 git 仓库 {CHANGE_REPO}(git 工具的 repo_path 都用这个路径)。\n"
    "代码库工具(find_symbol / read_source / get_callers / get_impact 等)分析的是改动之前的 httpx 源码, 行号和工作区一致。\n"
    "规则:\n"
    "1. 先用 git 工具看改动, 再用代码库工具确定改动落在哪个函数(按文件和行号对照定义位置)。\n"
    "2. 影响范围只依据 get_impact / get_callers 的结果, 区分 confirmed 和 inferred; 没有调用者也要明确说出来。\n"
    "3. 用户要求保存报告时调用 save_report; 被拒绝时按拒绝理由修改后再试。\n"
    "4. 用中文回答, 每条结论附证据(函数名、文件:行号)。"
)
IMPACT_TASK = "我在工作区改了代码还没提交。请找出改动了哪些函数, 分析每处改动(只算确认的调用)会影响哪些调用方, 然后把分析保存成报告。"


def make_change_repo():
    if CHANGE_REPO.exists():
        return
    shutil.copytree(ct.ensure_repo(), CHANGE_REPO)
    for rel, old, new in EDITS:
        path = CHANGE_REPO / rel
        text = path.read_text(encoding="utf-8")
        assert text.count(old) == 1, f"edit anchor not unique in {rel}"
        path.write_text(text.replace(old, new), encoding="utf-8")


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


def summarize(messages, seconds) -> dict:
    ai = [m for m in messages if isinstance(m, AIMessage)]
    usage = [m.usage_metadata or {} for m in ai]
    final = ai[-1] if ai else None
    return {
        "model": MODEL,
        "answer": final.content if final and not final.tool_calls else "",
        "model_calls": len(ai),
        "tool_calls": [c["name"] for m in ai for c in m.tool_calls],
        "prompt_tokens": sum(u.get("input_tokens", 0) for u in usage),
        "completion_tokens": sum(u.get("output_tokens", 0) for u in usage),
        "seconds": round(seconds, 1),
    }


# ---------- Part A ----------
async def part_a(lines):
    client = MultiServerMCPClient({"codebase": CONNECTIONS["codebase"]})
    lines += [
        "## Part A: session per call vs one persistent session (find_symbol x5, no model)",
        "",
    ]
    tools = {t.name: t for t in await client.get_tools()}
    start = time.perf_counter()
    for _ in range(5):
        await tools["find_symbol"].ainvoke({"name": "_merge_url"})
    lines.append(
        f"- client.get_tools() (new session per call): {time.perf_counter() - start:.2f}s for 5 calls"
    )
    async with client.session("codebase") as session:
        tools = {t.name: t for t in await load_mcp_tools(session)}
        start = time.perf_counter()
        for _ in range(5):
            await tools["find_symbol"].ainvoke({"name": "_merge_url"})
        lines.append(
            f"- client.session('codebase') (one session): {time.perf_counter() - start:.2f}s for 5 calls"
        )
    lines.append("")


# ---------- Part B ----------
async def run_mcp_task(
    question, system, tools, max_calls=MAX_MODEL_CALLS, middleware=(), **kwargs
):
    agent = create_agent(
        chat_model(MODEL),
        tools,
        system_prompt=system,
        middleware=[
            ModelCallLimitMiddleware(run_limit=max_calls, exit_behavior="end"),
            *middleware,
        ],
        **kwargs,
    )
    start = time.perf_counter()
    out = await agent.ainvoke({"messages": [HumanMessage(question)]})
    return summarize(out["messages"], time.perf_counter() - start)


def load_12a():
    spec_path = Path(__file__).resolve().parent / "12a_create_agent.py"
    spec = importlib.util.spec_from_file_location("task12a", spec_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


async def part_b(store, lines):
    m12a = load_12a()
    tasks = {t["id"]: t for t in m12a.build_tasks()}
    runs_12a = json.loads(RUNS_12A.read_text(encoding="utf-8"))
    ids = ["t01", "t02", "t04", "t07"]
    todo = [tid for tid in ids if f"mcp:{tid}" not in store]
    if todo:
        ensure_quota({MODEL: 12_000 * len(todo)})
        client = MultiServerMCPClient({"codebase": CONNECTIONS["codebase"]})
        async with client.session("codebase") as session:
            tools = [
                t for t in await load_mcp_tools(session) if t.name != "save_report"
            ]
            for tid in todo:
                print(f"== Part B {tid}")
                store[f"mcp:{tid}"] = await run_mcp_task(
                    tasks[tid]["question"], m12a.SYSTEM, tools, m12a.MAX_MODEL_CALLS
                )
                save_store(store)
    lines += [
        "## Part B: the same 12a questions, tools via MCP vs direct LangChain tools (kimi-k3.1-pro)",
        "",
        "| task | surface | correct | model calls | tools | prompt tok | seconds |",
        "|---|---|---|---|---|---|---|",
    ]
    for tid in ids:
        for name, rec in [
            ("direct (12a)", runs_12a[f"create_agent:{MODEL}:{tid}"]),
            ("MCP", store[f"mcp:{tid}"]),
        ]:
            ok = m12a.correct(tasks[tid], rec["answer"], len(rec["tool_calls"]))
            lines.append(
                f"| {tid} | {name} | {'Y' if ok else 'N'} | {rec['model_calls']} | {rec['tool_calls']} | "
                f"{rec['prompt_tokens']} | {rec['seconds']} |"
            )
    lines.append("")


# ---------- Part C ----------
def report_files():
    return sorted(REPORT_DIR.glob("*.md")) if REPORT_DIR.exists() else []


async def part_c(store, lines):
    key = "impact:with_hitl"
    if key not in store:
        ensure_quota({MODEL: 40_000})
        for f in report_files():
            f.unlink()
        client = MultiServerMCPClient(CONNECTIONS)
        async with client.session("codebase") as cb, client.session("git") as git:
            tools = await load_mcp_tools(cb) + [
                t for t in await load_mcp_tools(git) if t.name in GIT_ALLOWLIST
            ]
            agent = create_agent(
                chat_model(MODEL),
                tools,
                system_prompt=SYSTEM_IMPACT,
                middleware=[
                    ModelCallLimitMiddleware(
                        run_limit=MAX_MODEL_CALLS, exit_behavior="end"
                    ),
                    HumanInTheLoopMiddleware(interrupt_on={"save_report": True}),
                ],
                checkpointer=InMemorySaver(),
            )
            config = {"configurable": {"thread_id": "impact-1"}}
            decisions = [
                {"type": "reject", "message": f"报告标题里加上日期 {DATE}, 再保存一次"},
                {"type": "approve"},
            ]
            reviews = []
            start = time.perf_counter()
            out = await agent.ainvoke({"messages": [HumanMessage(IMPACT_TASK)]}, config)
            while out.get("__interrupt__") and decisions:
                request = out["__interrupt__"][0].value["action_requests"][0]
                decision = decisions.pop(0)
                reviews.append(
                    {
                        "title": request["args"].get("title"),
                        "decision": decision["type"],
                    }
                )
                print(
                    f"== review: save_report(title={request['args'].get('title')!r}) -> {decision['type']}"
                )
                out = await agent.ainvoke(
                    Command(resume={"decisions": [decision]}), config
                )
            record = summarize(out["messages"], time.perf_counter() - start)
            record["reviews"] = reviews
            record["pending_interrupt"] = bool(out.get("__interrupt__"))
            record["report_files"] = [str(f.relative_to(ROOT)) for f in report_files()]
            record["report_text"] = (
                report_files()[0].read_text(encoding="utf-8") if report_files() else ""
            )
            store[key] = record
            save_store(store)
    rec = store[key]
    text = (rec["answer"] + rec["report_text"]).lower()
    impact = ct.get_impact("httpx._client.BaseClient._merge_url", depth=2)[
        "affected_by_hop"
    ]
    expected = ["_merge_url", "raise_for_status"] + sorted(
        {q.rsplit(".", 1)[-1] for v in impact.values() for q in v}
    )
    found = {k: k.lower() in text for k in expected}
    lines += [
        "## Part C: change impact with two servers + human approval",
        "",
        f"- tools given to the model: codebase (7) + git allowlist {GIT_ALLOWLIST}",
        f"- tool sequence: {rec['tool_calls']}",
        f"- reviews: {rec['reviews']}; still waiting for approval at the end: {rec['pending_interrupt']}",
        f"- report files: {rec['report_files']}; title has the date: {DATE in rec['report_text'].splitlines()[0] if rec['report_text'] else False}",
        f"- expected names mentioned (answer + report): {found}",
        f"- model calls {rec['model_calls']}, prompt tokens {rec['prompt_tokens']}, output {rec['completion_tokens']}, {rec['seconds']}s",
        "",
        "Final answer:",
        "",
        "```text",
        rec["answer"][:2500],
        "```",
        "",
    ]


# ---------- Part D ----------
async def part_d(lines):
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_server_git", "--repository", str(CHANGE_REPO)],
        env=ENV,
    )
    async with (
        stdio_client(params) as (read, write),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        tools = (await session.list_tools()).tools
        outside = await session.call_tool("git_status", {"repo_path": str(ROOT)})
    lines += [
        "## Part D: least privilege",
        "",
        "| git tool | readOnlyHint | destructiveHint | given to the model |",
        "|---|---|---|---|",
        *[
            f"| {t.name} | {t.annotations.readOnlyHint} | {t.annotations.destructiveHint} | {t.name in GIT_ALLOWLIST} |"
            for t in tools
        ],
        "",
        f"- git_status with repo_path outside --repository: isError={outside.isError}, {outside.content[0].text[:200]!r}",
        "",
    ]


async def amain():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    make_change_repo()
    store = load_store()
    lines = [f"# 12d agent + MCP ({datetime.now(UTC):%Y-%m-%d %H:%M} UTC)", ""]
    await part_a(lines)
    await part_d(lines)
    await part_b(store, lines)
    await part_c(store, lines)
    with REPORT_PATH.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    asyncio.run(amain())


# === 讲给我听(用自己的话回答, 参考答案在 docs/notes.md §4) ===
# 1. client.get_tools() 和 client.session(...) 拿到的工具有什么区别? 生产环境你会用哪种, 为什么?
# 2. git server 自己把 git_reset 标成 destructive, 我们为什么还要自己写 allowlist? server 端的 --repository 限制又防住了什么?
# 3. 人工审批被拒绝之后, 模型看到的是什么? 为什么审批需要 checkpointer?
# 4. Part B 里走 MCP 和直接调用, token 和耗时差在哪里? 值不值?
# 5. Part C 的调用图建在改动之前的源码上, 这对影响分析是对的还是错的? 什么情况下会出问题?
