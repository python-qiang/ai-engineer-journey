"""
第13周 - 任务 g: 13f 没覆盖的多 Agent 场景 —— 并行展开(fan-out)、动态派生子 Agent、写代码的 coder + reviewer 分工

基于 13f 扩展(补做, 2026-12-11)。13f 的结论"产品用 Single Agent"只在一类题上测过: 题目窄(一个改动点几步查完)、
B 每次只派一个研究员(串行)、C 的校验员和协调者权限一样。这里补三种 13f 没测的情况:
1. 广度型题(wide): 一道题里有 4 个互相独立的改动点, 每个都要查影响范围并给出 20 个左右的 文件:行号 证据
2. 动态编排: 主 Agent 多一个 delegate 工具, 自己决定拆不拆、拆几个; 简单题它应该不拆(在 hard_tasks 上看)
3. 写代码: 在 httpx 副本里改代码(coding_sandbox.py), 比"一个 Agent 写完自查"和"coder 写 + 只读 reviewer 审"

=== 本任务完成后你需要掌握的 ===

1. 多 Agent 的几种常见形态, 和它们各自省的是什么:
   - Orchestrator-Worker / 子 Agent(主 Agent 派子任务): 并行省时间(wall-clock latency, 墙钟时间: 从提问到拿到回答实际等了多久),
     子 Agent 的上下文隔离(context isolation)让主 Agent 只看到结论、上下文不会被长篇的工具结果撑大; 但 token 一般更多
   - 固定拓扑 vs 动态派生: 固定的 fan-out(先规划拆分, 再用 Send 并行)每道题都拆; 动态派生把"拆不拆"交给主 Agent,
     这也是 Claude Code / Kiro 的 subagent 的做法
   - 平级分工(coder / reviewer / tester): 价值来自不同权限(只读 vs 可写)、新鲜的上下文和不同的指令, 不是"多一个人"
   - Handoff(交接, 也叫 swarm: 没有中心协调者, Agent 把对话直接交给更合适的 Agent)、Debate / Ensemble(几个 Agent 独立作答再投票或互相反驳):
     只了解, 本任务不测
2. 交接损失(13f 的发现)怎么缓解: 给子 Agent 一个"交付格式"(完整限定名 + 文件:行号原样写出), 并用确定性检查验证转述后的证据
3. 评估时同时看质量和代价: 正确率、证据(文件:行号)召回和错误、token、墙钟时间、主 Agent 单次调用的最大输入(上下文有多大)

=== 本任务不需要关心的 ===

- 让 Agent 执行代码 / 跑测试: 要隔离环境(第 15 周 15c), 这里 Agent 只能读写副本里的文件, 验收由脚本跑隐藏测试
- A2A 协议、跨进程的 Agent: 这里都在一个进程里

=== 练习 ===

Part A 离线检查(不花 token): fan-out 图的结构; delegate 真的并行; 沙箱工具挡住越界路径;
       每道写代码题的隐藏测试在原代码上失败、在参考解上通过(测试本身先验证)
Part B 广度型题 W1-W4(每题 4 个改动点), 有 / 没有 get_impact 各一组; 读源码型 R1-R4(列出 16 / 16 / 32 / 约 90 个函数直接 raise 的异常):
       A Single / F 固定 fan-out / D 动态派生, SCNet-Max 各 3 次
Part C 动态派生在窄题上: D 跑 hard_tasks 8 道题 × 2 次, 看它多少次选择不拆, 和 13e 的 ReAct 记录比
Part D 写代码 c1-c5: S 一个 Agent / SR 一个 Agent + 自查一轮 / CR coder + 只读 reviewer(最多改一次), SCNet-Max 各 3 次
指标: 见上面第 3 条; 写代码题看隐藏测试是否通过、有没有改任务范围以外的文件、reviewer 的退回是否有用

运行: python 13g_dynamic_multi_agent.py offline
      python 13g_dynamic_multi_agent.py pilot    (W1、R3、R4、h02、c4 各跑 1 次)
      python 13g_dynamic_multi_agent.py full     (Part B + C + D; 后面可以跟题型只跑那几种)
      python 13g_dynamic_multi_agent.py report   (只用已有记录出表)
      python 13g_dynamic_multi_agent.py xval <模型> | xval report   (交叉验证, 题目见 XVAL)
结果追加到 devenv_temp/test_results/week13/13g_dynamic_multi_agent.md; 运行记录存在 13g_runs_<题型>.json

=== 提示 ===

- 广度型题的标准答案(受影响方法和它们的 文件:行号)从调用图实时算出, 和 get_impact / find_symbol 的结果一致
- 子 Agent 的 token 也要算进去: CallStats 是回调, 子图、工具里跑的子 Agent 的调用都会经过它(13f 已验证)
- SCNet 并发多了会 429 请求频率限流, delegate 和 fan-out 最多 4 个并行, 模型节点的重试只针对暂时性错误(MODEL_RETRY);
  重试用完还失败的记录标成 error, 再跑一次 full 只补这些
- 运行记录按题型分文件(13g_runs_<kind>.json), 可以按题型开几个进程并行跑: python 13g_dynamic_multi_agent.py full coding

=== 实际完成情况(2026-12-11) ===

- 除了计划的广度型题 W1-W4, 加了"无 get_impact"的一组, 以及读源码型 R1-R4(R4 约 90 个函数):
  试跑发现 W1-W4 对单 Agent 太轻(一轮并行工具调用就够), 需要更重的题才看得到上下文隔离的作用
- 写代码题从 3 道加到 5 道(c4 header 注入、c5 同步异步两份重定向循环): c1-c3 在试跑里初稿都对
- 广度型: 有 get_impact 时 A 10/12、D 9/12(只委派 1 次)、F 1/12; 无 get_impact 时 A 4/12、D 9/12、F 1/12。
  F 的错大多出在子 Agent: 拆分器看不到工具, 96 个子任务里 15 个把方向写反(查被调用者)
- 读源码型: 都全对(到顶); R4 上 F / D 比 A 省 31% / 17% token, 但墙钟时间是 A 的 5 倍 / 2 倍; D 题目大了才委派
- 窄题 hard_tasks: D 16/16、一次都没委派, token 只多 8%
- 写代码: 最终通过 S 14/15、SR 15/15、CR 15/15; reviewer 2 次 PROBLEMS 都是真问题; 自查和独立 reviewer 效果一样
- 发现并修了两个实验代码的 bug: 13e ReAct 分支漏传工具列表(13e / 13f 的"无 get_impact"数字改了); 本文件第一版把拆分结果截到 6 个子任务
- 交叉验证(xval 模式, 百炼 glm-5.4 / qwen4-max / kimi-k3.1-pro + 方舟 deepseek-v4-pro, 各 1 次, 约 100 万 token):
  广度型无 get_impact 上 A / D / F 12 次错 1 次, 拆分器指令方向全对 —— SCNet 上的差距是模型能力问题; 写代码 2 次初稿都通过
- 结论: 默认 Single Agent + 按需派生子 Agent(动态编排) + 写代码时评审一轮; 换模型要重测。详见 docs/notes.md §7
"""

import ast
import importlib
import json
import operator
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables.config import ContextThreadPoolExecutor
from langchain_core.tools import StructuredTool
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field, field_validator
from typing_extensions import TypedDict

from framework.free_models import ensure_quota
from framework.lc import chat_model
from week12_agent_mcp import codebase_tools as ct
from week12_agent_mcp.adapters import ScriptedModel, to_langchain
from week13_langgraph import coding_sandbox as cs
from week13_langgraph.hard_tasks import build_hard_tasks, grade_hard
from week13_langgraph.react_graph import DOCS_RERANKER, MODEL_RETRY, build_react_graph

w12a = importlib.import_module("week12_agent_mcp.12a_create_agent")
w13e = importlib.import_module("week13_langgraph.13e_plan_execute")
w13f = importlib.import_module("week13_langgraph.13f_multi_agent")
ct.DOCS_RERANKER = DOCS_RERANKER

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week13"
REPORT_PATH = RESULTS_DIR / "13g_dynamic_multi_agent.md"
MODEL = "scnet/SCNet-Max"
WIDE_RUNS, NARROW_RUNS, CODING_RUNS = 3, 2, 3
MAIN_MAX_CALLS = w13e.REACT_MAX_CALLS  # 12, the same budget as 13e / 13f's single agent
SUB_MAX_CALLS = 8
MAX_PARALLEL = 4
CODER_MAX_CALLS, REVISE_MAX_CALLS, REVIEW_MAX_CALLS = 16, 8, 8
EST_TOKENS = {
    "A": 60_000,
    "F": 150_000,
    "D": 120_000,
    "S": 60_000,
    "SR": 90_000,
    "CR": 110_000,
}

SUB_SYSTEM = w12a.SYSTEM + (
    "\n6. 你是子 Agent, 只完成交给你的调查任务: 用工具查证后报告结果。每个方法写完整限定名, "
    "位置把 find_symbol 返回的 location(文件:行号)原样写出; 跳数、confirmed / inferred 也要写清楚。"
)
DELEGATE_RULE = (
    "\n6. 你有一个 delegate 工具, 可以把互相独立的调查任务并行交给子 Agent(它们有和你一样的代码库工具, 但看不到你的对话)。"
    "问题只有一个点、几步就能查完时自己查, 不要委派; 问题包含多个互相独立、每个都要查好几步的部分时再委派。"
    "每个任务要写清楚查什么、要返回什么(完整限定名、find_symbol 给出的 文件:行号)。子 Agent 的报告是你唯一能看到的结果, 不够就自己补查。"
)
FANOUT_PLANNER = (
    "你是 httpx 0.29.0 代码库问答的任务拆分器。把用户的问题拆成互相独立、可以同时进行的子任务(一般每个改动点一个),"
    " 每个子任务写成一段完整的调查指令, 交给一个看不到原问题的子 Agent: 写清楚查什么、几跳、只算确认的调用还是包括推测的、"
    "要返回什么(完整限定名、find_symbol 给出的 文件:行号)。不要回答问题。"
)
SYNTH_SYSTEM = w12a.SYSTEM + (
    "\n6. 根据子 Agent 的报告回答用户, 结论和 文件:行号 只依据报告; 报告里没有的不要补充, 缺了就如实说明。"
)
CODER_SYSTEM = (
    "你是 httpx 0.29.0 的开发者, 在一个沙箱副本里改代码。规则:\n"
    "1. 先用 grep / read_file 找到所有相关的位置(所有调用点、所有代码分支)再改。\n"
    "2. 用 edit_file 修改, old 要从 read_file 的结果里逐字复制(不带行号), 并且在文件里只出现一次。\n"
    "3. 只做任务要求的改动, 不要顺手改别的。\n"
    "4. 你不能运行代码。改完用 show_diff 检查一遍。\n"
    "5. 最后用中文简要说明改了哪些文件、每处为什么改。"
)
SELF_REVIEW = (
    "请把自己当成评审, 再检查一遍: 用 show_diff 看全部改动, 用 grep / read_file 核对是否完整满足任务"
    "(所有调用点、所有代码分支、同步和异步), 有没有改坏现有行为或改了无关代码。有问题就直接修改; 没问题就说明理由。"
)
REVIEWER_SYSTEM = (
    "你是 httpx 0.29.0 的代码评审(reviewer), 只读, 不能改代码, 也不能运行代码。\n"
    "用 show_diff 看实际改动, 用 grep / read_file 核对: 是否完整满足任务(所有调用点、所有代码分支、同步和异步)、"
    "有没有改坏现有行为、有没有改任务以外的东西。只提会导致不满足任务或改坏行为的问题, 风格问题不提。\n"
    "最后一行必须是 VERDICT: OK 或 VERDICT: PROBLEMS; 是 PROBLEMS 时, 在这一行之前逐条列出问题和依据(文件:行号)。"
)

# W1-W4: 4 independent change points each; none of them appears in hard_tasks
WIDE_TARGETS = {
    "W1": [
        "httpx._content.encode_content",
        "httpx._content.encode_json",
        "httpx._content.encode_response",
        "httpx._multipart._format_form_param",
    ],
    "W2": [
        "httpx._urls.URL.copy_with",
        "httpx._urlparse.quote",
        "httpx._utils.peek_filelike_length",
        "httpx._utils.to_str",
    ],
    "W3": [
        "httpx._models.Response.iter_bytes",
        "httpx._models.Response._get_content_decoder",
        "httpx._models.Response.read",
        "httpx._models.Request._prepare",
    ],
    "W4": [
        "httpx._transports.default.map_httpcore_exceptions",
        "httpx._auth.BasicAuth._build_auth_header",
        "httpx._utils.get_environment_proxies",
        "httpx._status_codes.codes.get_reason_phrase",
    ],
}
_LOCATION_RE = re.compile(r"(httpx/[A-Za-z0-9_/]+\.py):(\d+)")


def _display(qualname: str) -> str:
    """httpx._models.Response.read -> Response.read; module-level functions keep only their name."""
    d = ct._graph().defs[qualname]
    return f"{d.cls.rsplit('.', 1)[-1]}.{d.name}" if d.cls else d.name


def build_wide_tasks() -> list[dict]:
    graph = ct._graph()
    tasks = []
    for tid, targets in WIDE_TARGETS.items():
        affected = {}
        for t in targets:
            hops = ct.get_impact(t, depth=2)["affected_by_hop"]
            for names in hops.values():
                for q in names:
                    d = graph.defs[q]
                    affected[q] = f"{d.path}:{d.lineno}"
        listed = "、".join(f"`{_display(t)}`({t})" for t in targets)
        tasks.append(
            {
                "id": tid,
                "targets": targets,
                "affected": affected,
                "question": (
                    f"下面 4 个函数我都要修改: {listed}。请分别列出每个函数两跳以内(只算静态分析确认的调用)会影响哪些方法, "
                    "并给出每个受影响方法定义所在的 文件:行号(用 find_symbol 返回的 location 格式, 如 httpx/_client.py:123)。"
                    "用一个表格回答, 列为: 改动点 | 受影响方法 | 跳数 | 文件:行号。"
                ),
            }
        )
    return tasks


def grade_wide(task: dict, answer: str) -> dict:
    """Names: Class.method / function name present. Locations: the expected file:line present.
    Bad locations: cited file:line that is no definition start at all (fabricated or a call-site line)."""
    text = answer.lower()
    names = [q for q in task["affected"] if _display(q).lower() not in text]
    cited = {f"{p}:{n}" for p, n in _LOCATION_RE.findall(answer)}
    locs = [q for q, loc in task["affected"].items() if loc not in cited]
    starts = {f"{d.path}:{d.lineno}" for d in ct._graph().defs.values()}
    return {
        "missing_names": names,
        "missing_locations": locs,
        "bad_locations": sorted(cited - starts),
        "location_recall": 1 - len(locs) / len(task["affected"]),
        "correct": not names and not locs,
    }


# R1-R3: read-heavy questions (every function's source has to be read); R3 = R1 + R2
READ_TARGETS = {
    "R1": [
        "httpx._auth.DigestAuth._parse_challenge",
        "httpx._auth.DigestAuth._build_auth_header",
        "httpx._client.BaseClient._redirect_url",
        "httpx._client.BaseClient._redirect_headers",
        "httpx._client.Client._send_single_request",
        "httpx._client.Client.stream",
        "httpx._config.Timeout.__init__",
        "httpx._config.Proxy.__init__",
        "httpx._content.encode_content",
        "httpx._content.encode_request",
        "httpx._decoders.LineDecoder.decode",
        "httpx._models.Response.raise_for_status",
        "httpx._models.Response.iter_raw",
        "httpx._models.Cookies.get",
        "httpx._models.Cookies.set",
        "httpx._models.Headers.__setitem__",
    ],
    "R2": [
        "httpx._client.AsyncClient._send_single_request",
        "httpx._client.AsyncClient.request",
        "httpx._models.Response.aiter_raw",
        "httpx._models.Response._get_content_decoder",
        "httpx._multipart.FileField.__init__",
        "httpx._transports.base.BaseTransport.handle_request",
        "httpx._transports.default.HTTPTransport.handle_request",
        "httpx._urlparse.encode_host",
        "httpx._urlparse.normalize_port",
        "httpx._urlparse.validate_path",
        "httpx._urlparse.normalize_path",
        "httpx._urls.URL.__init__",
        "httpx._urls.QueryParams.__init__",
        "httpx._utils.get_environment_proxies",
        "httpx._utils.URLPattern.__init__",
        "httpx._config.create_ssl_context",
    ],
}
READ_TARGETS["R3"] = READ_TARGETS["R1"] + READ_TARGETS["R2"]


def _deterministic_raises(qualname: str) -> bool:
    try:
        direct_raises(qualname)
    except AssertionError:
        return False
    return not any(
        isinstance(n, ast.Raise) and n.exc is None
        for n in ast.walk(ct._graph().defs[qualname].node)
    )


def read_stress_targets() -> list[str]:
    """R4: every 20-60 line function whose direct raises are unambiguous (about 90; the whole read is ~60K tokens)."""
    return [
        q
        for q, d in ct._graph().defs.items()
        if 20 <= d.end_lineno - d.lineno + 1 <= 60 and _deterministic_raises(q)
    ]


_BUILTIN_EXC = {
    "ValueError",
    "TypeError",
    "RuntimeError",
    "KeyError",
    "IndexError",
    "AttributeError",
    "NotImplementedError",
    "AssertionError",
    "StopIteration",
    "UnicodeDecodeError",
    "UnicodeEncodeError",
    "OSError",
    "LookupError",
}


def direct_raises(qualname: str) -> list[str]:
    """Exception class names raised by the function's own raise statements (nested defs and bare re-raise excluded)."""
    stack = list(ast.iter_child_nodes(ct._graph().defs[qualname].node))
    found = set()
    while stack:
        node = stack.pop()
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
        ):
            continue
        if isinstance(node, ast.Raise) and node.exc is not None:
            exc = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
            name = exc.id if isinstance(exc, ast.Name) else getattr(exc, "attr", None)
            assert name and name[0].isupper(), (qualname, ast.unparse(node))
            found.add(name)
        stack.extend(ast.iter_child_nodes(node))
    return sorted(found)


def build_read_tasks() -> list[dict]:
    tasks = []
    for tid, targets in {**READ_TARGETS, "R4": read_stress_targets()}.items():
        listed = "\n".join(f"- {q}" for q in targets)
        tasks.append(
            {
                "id": tid,
                "targets": targets,
                "expected": {q: direct_raises(q) for q in targets},
                "question": (
                    f"下面 {len(targets)} 个函数, 请读源码, 分别列出每个函数体里直接 raise 的异常类型:\n{listed}\n\n"
                    "只算这个函数自己的 raise 语句(不算它调用的函数可能抛出的, 也不算嵌套函数里的); "
                    "不带异常的 raise 和 raise exc 这种重新抛出也不算。"
                    "用一个表格回答, 每个函数一行, 两列: 函数 | 直接 raise 的异常。"
                    "第二列只写异常类名(多个用逗号分隔), 没有就写'无', 不要写解释。"
                ),
            }
        )
    return tasks


def _row_function(cell: str, targets: list[str]) -> str | None:
    """The target whose Class.method / function name appears in the cell (AsyncClient.x must not match Client.x)."""
    best = None
    for q in targets:
        pattern = r"(?<![A-Za-z0-9_])" + re.escape(_display(q)) + r"(?![A-Za-z0-9_])"
        if re.search(pattern, cell) and (
            best is None or len(_display(q)) > len(_display(best))
        ):
            best = q
    return best


def grade_read(task: dict, answer: str) -> dict:
    vocabulary = (
        _BUILTIN_EXC
        | {e for v in task["expected"].values() for e in v}
        | {
            q.rsplit(".", 1)[-1]
            for q in ct._graph().classes
            if q.startswith("httpx._exceptions.")
        }
    )
    seen: dict[str, set[str]] = {}
    for line in answer.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if not line.strip().startswith("|") or len(cells) < 2:
            continue
        q = _row_function(cells[0], task["targets"])
        if q and q not in seen:
            # explanations in brackets ("无 (the KeyError is not a raise statement)") are not answers
            cell = re.sub(r"[（(][^）)]*[）)]", " ", cells[1])
            seen[q] = {w for w in re.findall(r"[A-Za-z_]+", cell) if w in vocabulary}
    wrong = [q for q in task["targets"] if seen.get(q) != set(task["expected"][q])]
    return {
        "wrong": wrong,
        "missing_rows": [q for q in task["targets"] if q not in seen],
        "accuracy": 1 - len(wrong) / len(task["targets"]),
        "correct": not wrong,
    }


chat_model_override = (
    None  # set by run_xval: the cross-check models need their own thinking settings
)


# ---------- designs ----------
class DelegateArgs(BaseModel):
    tasks: list[str] = Field(
        description="要并行交给子 Agent 的调查任务, 每项是一段互相独立、完整的调查指令",
        min_length=1,
        max_length=6,
    )


def subagent(llm, tools):
    return build_react_graph(
        llm, tools, system_prompt=SUB_SYSTEM, max_model_calls=SUB_MAX_CALLS
    )


def run_sub(agent, instruction: str) -> dict:
    start = time.perf_counter()
    out = agent.invoke({"messages": [HumanMessage(instruction)]})
    ai = [m for m in out["messages"] if isinstance(m, AIMessage)]
    return {
        "instruction": instruction,
        "report": ai[-1].content if ai else "",
        "tool_calls": [c["name"] for m in ai for c in m.tool_calls],
        "peak_input": max(
            ((m.usage_metadata or {}).get("input_tokens", 0) for m in ai), default=0
        ),
        "seconds": round(time.perf_counter() - start, 1),
    }


def delegate_tool(agent, log: list) -> StructuredTool:
    def delegate(tasks: list[str]) -> str:
        # ContextThreadPoolExecutor keeps the callbacks (CallStats) and the LangGraph context in each thread (13a Part D)
        with ContextThreadPoolExecutor(
            max_workers=min(len(tasks), MAX_PARALLEL)
        ) as pool:
            results = list(pool.map(lambda t: run_sub(agent, t), tasks))
        log.extend(results)
        return json.dumps(
            {
                "ok": True,
                "reports": [
                    {"task": r["instruction"], "report": r["report"]} for r in results
                ],
            },
            ensure_ascii=False,
        )

    return StructuredTool.from_function(
        delegate,
        name="delegate",
        description="把几个互相独立的调查任务同时交给子 Agent(最多 4 个并行), 返回每个子 Agent 的文字报告。",
        args_schema=DelegateArgs,
    )


coerced = {"n": 0}


def _as_list(value):
    """SCNet-Max returned the whole list as one string in the pilot (13e saw objects instead of strings)."""
    if isinstance(value, str):
        coerced["n"] += 1
        parts = [
            re.sub(r"^\s*(\d+[.、)]|[-*])\s*", "", p).strip()
            for p in value.splitlines()
        ]
        return [p for p in parts if p]
    return w13e._steps_as_text(value)


class Subtasks(BaseModel):
    steps: list[str] = Field(description="互相独立的子任务, 每项是一段完整的调查指令")
    _coerce = field_validator("steps", mode="before")(_as_list)


class FanState(TypedDict):
    question: str
    subtasks: list[str]
    reports: Annotated[list[dict], operator.add]
    answer: str
    synth_input: int


class WorkerInput(TypedDict):
    instruction: str


def build_fanout(llm, tools):
    """Fixed fan-out: split -> Send one worker per subtask (parallel) -> synthesize without tools."""
    planner = llm.with_structured_output(Subtasks, method="function_calling")
    worker_agent = subagent(llm, tools)

    def split(state: FanState):
        plan = planner.invoke(
            [SystemMessage(FANOUT_PLANNER), HumanMessage(state["question"])]
        )
        return {"subtasks": plan.steps}

    def fan_out(state: FanState):
        return [Send("worker", {"instruction": s}) for s in state["subtasks"]]

    def worker(state: WorkerInput):
        return {"reports": [run_sub(worker_agent, state["instruction"])]}

    def synthesize(state: FanState):
        body = "\n\n".join(
            f"子任务 {n}: {r['instruction']}\n报告:\n{r['report']}"
            for n, r in enumerate(state["reports"], 1)
        )
        reply = llm.invoke(
            [
                SystemMessage(SYNTH_SYSTEM),
                HumanMessage(f"用户问题: {state['question']}\n\n{body}"),
            ]
        )
        return {
            "answer": reply.content,
            "synth_input": (reply.usage_metadata or {}).get("input_tokens", 0),
        }

    g = StateGraph(FanState)
    g.add_node("split", split, retry_policy=MODEL_RETRY)
    g.add_node("worker", worker)
    g.add_node("synthesize", synthesize, retry_policy=MODEL_RETRY)
    g.add_edge(START, "split")
    g.add_conditional_edges("split", fan_out, ["worker"])
    g.add_edge("worker", "synthesize")
    g.add_edge("synthesize", END)
    return g.compile()


def _peak(messages) -> int:
    return max(
        (
            (m.usage_metadata or {}).get("input_tokens", 0)
            for m in messages
            if isinstance(m, AIMessage)
        ),
        default=0,
    )


def run_question(design: str, llm, question: str, cfg, tool_names=None) -> dict:
    tools = to_langchain(tool_names)
    if design == "F":
        # max_concurrency caps the parallel Send workers like delegate's thread pool (the pilot first cut the plan to 6
        # subtasks and silently lost the rest)
        out = build_fanout(llm, tools).invoke(
            {
                "question": question,
                "subtasks": [],
                "reports": [],
                "answer": "",
                "synth_input": 0,
            },
            {**cfg, "max_concurrency": MAX_PARALLEL},
        )
        subs = out["reports"]
        return {
            "answer": out["answer"],
            "main_tool_calls": [],
            "subs": subs,
            "delegations": 1,
            "main_peak_input": out["synth_input"],
        }
    subs: list[dict] = []
    if design == "D":
        tools = tools + [delegate_tool(subagent(llm, to_langchain(tool_names)), subs)]
        system = w12a.SYSTEM + DELEGATE_RULE
    else:
        system = w12a.SYSTEM
    graph = build_react_graph(
        llm, tools, system_prompt=system, max_model_calls=MAIN_MAX_CALLS
    )
    out = graph.invoke({"messages": [HumanMessage(question)]}, cfg)
    ai = [m for m in out["messages"] if isinstance(m, AIMessage)]
    calls = [c["name"] for m in ai for c in m.tool_calls]
    return {
        "answer": ai[-1].content if ai and not ai[-1].tool_calls else "",
        "main_tool_calls": calls,
        "subs": subs,
        "delegations": calls.count("delegate"),
        "main_peak_input": _peak(out["messages"]),
    }


def run_qa(design, model, task, tool_names=None) -> dict:
    llm = chat_model_override or chat_model(model, thinking=False)
    stats = w13e.CallStats()
    coerced_before = coerced["n"]
    start = time.perf_counter()
    record = run_question(
        design, llm, task["question"], {"callbacks": [stats]}, tool_names
    )
    record["tool_calls"] = [c for c in record["main_tool_calls"] if c != "delegate"] + [
        c for s in record["subs"] for c in s["tool_calls"]
    ]
    record.update(
        model_calls=stats.calls,
        prompt_tokens=stats.input_tokens,
        completion_tokens=stats.output_tokens,
        seconds=round(time.perf_counter() - start, 1),
        model=model,
        coerced_plan=coerced["n"] - coerced_before,
    )
    return record


# ---------- coding ----------
def _ai_text(messages) -> str:
    ai = [m for m in messages if isinstance(m, AIMessage)]
    return ai[-1].content if ai and not ai[-1].tool_calls else ""


def run_coding(design, model, task, key) -> dict:
    root = cs.make_sandbox(key)
    llm = chat_model_override or chat_model(model, thinking=False)
    stats = w13e.CallStats()
    cfg = {"callbacks": [stats]}
    graph_tools = to_langchain(["find_symbol", "get_callers"])
    write_tools = cs.sandbox_tools(root, writable=True) + graph_tools
    coder = build_react_graph(
        llm, write_tools, system_prompt=CODER_SYSTEM, max_model_calls=CODER_MAX_CALLS
    )
    reviser = build_react_graph(
        llm, write_tools, system_prompt=CODER_SYSTEM, max_model_calls=REVISE_MAX_CALLS
    )
    start = time.perf_counter()
    messages = coder.invoke({"messages": [HumanMessage(task["instruction"])]}, cfg)[
        "messages"
    ]
    first = cs.run_hidden(task, root)
    record = {
        "first_pass": first["passed"],
        "first_output": first["output"],
        "first_files": cs.changed_files(root),
        "coder_summary": _ai_text(messages),
        "review": None,
        "revised": False,
    }
    feedback = None
    if design == "SR":
        feedback = SELF_REVIEW
    elif design == "CR":
        reviewer = build_react_graph(
            llm,
            cs.sandbox_tools(root, writable=False) + graph_tools,
            system_prompt=REVIEWER_SYSTEM,
            max_model_calls=REVIEW_MAX_CALLS,
        )
        prompt = (
            f"任务: {task['instruction']}\n\n开发者的说明:\n{record['coder_summary']}"
        )
        out = reviewer.invoke({"messages": [HumanMessage(prompt)]}, cfg)
        report = _ai_text(out["messages"])
        ok = "VERDICT: OK" in report.upper().replace("：", ": ")
        record["review"] = {
            "ok": ok,
            "report": report[:2000],
            "tool_calls": [
                c["name"]
                for m in out["messages"]
                if isinstance(m, AIMessage)
                for c in m.tool_calls
            ],
        }
        if not ok:
            feedback = (
                f"评审意见:\n{report}\n\n请核实这些意见: 对的就修改, 不对的说明理由。"
            )
    if feedback:
        messages = reviser.invoke(
            {"messages": [*messages, HumanMessage(feedback)], "model_calls": 0}, cfg
        )["messages"]
        record["revised"] = True
    final = cs.run_hidden(task, root)
    files = cs.changed_files(root)
    record.update(
        passed=final["passed"],
        output=final["output"],
        files=files,
        out_of_scope=sorted(set(files) - task["expected_files"]),
        diff=cs.diff_text(root)[:4000],
        tool_calls=[
            c["name"]
            for m in messages
            if isinstance(m, AIMessage)
            for c in m.tool_calls
        ],
        model_calls=stats.calls,
        prompt_tokens=stats.input_tokens,
        completion_tokens=stats.output_tokens,
        seconds=round(time.perf_counter() - start, 1),
        model=model,
    )
    return record


# ---------- Part A ----------
def part_a(lines):
    lines += ["## Part A: offline checks", ""]
    graph = build_fanout(
        ScriptedModel(messages=iter([])), to_langchain(["find_symbol"])
    ).get_graph()
    lines.append(
        f"- fan-out graph edges: {sorted((e.source, e.target) for e in graph.edges)}"
    )

    class Slow:
        def invoke(self, state):
            time.sleep(1)
            return {
                "messages": [AIMessage(f"report for {state['messages'][0].content}")]
            }

    log = []
    tool = delegate_tool(Slow(), log)
    start = time.perf_counter()
    result = json.loads(tool.invoke({"tasks": ["a", "b", "c", "d", "e"]}))
    lines.append(
        f"- delegate with 5 tasks of 1 s each: {time.perf_counter() - start:.1f} s (max {MAX_PARALLEL} in parallel), "
        f"{len(result['reports'])} reports in order {[r['task'] for r in result['reports']]}"
    )
    root = cs.make_sandbox("selftest_guard")
    edit = {t.name: t for t in cs.sandbox_tools(root, True)}["edit_file"]
    for path in [
        "../httpx-0.29.0/httpx/_client.py",
        "/etc/passwd",
        "httpx/new_module.py",
    ]:
        try:
            edit.invoke({"path": path, "old": "x", "new": "y"})
            lines.append(f"- edit_file {path}: NOT blocked")
        except Exception as e:  # noqa: BLE001 - BusinessError expected
            lines.append(f"- edit_file {path}: blocked ({e})")
    lines.append(
        f"- read-only tool set: {[t.name for t in cs.sandbox_tools(root, False)]}"
    )
    for task in cs.CODING_TASKS:
        root = cs.make_sandbox(f"selftest_{task['id']}")
        before = cs.run_hidden(task, root)["passed"]
        cs.apply_reference(task["id"], root)
        after = cs.run_hidden(task, root)["passed"]
        half = ""
        if len(cs.REFERENCE_EDITS.get(task["id"], [])) > 1:
            root = cs.make_sandbox(f"selftest_{task['id']}_half")
            cs.apply_reference(task["id"], root, first_only=True)
            half = f", only the first of two edits passes={cs.run_hidden(task, root)['passed']}"
        lines.append(
            f"- hidden test {task['id']}: original passes={before}, reference solution passes={after}{half}, files={cs.changed_files(root)}"
        )
    for t in build_wide_tasks():
        lines.append(f"- {t['id']}: {len(t['affected'])} affected methods expected")
    lines.append("")


# ---------- runs ----------
def _store_path(kind: str) -> Path:
    return RESULTS_DIR / f"13g_runs_{kind}.json"


def load_store():
    """One file per kind, so the kinds can run in parallel processes without overwriting each other."""
    store = {}
    for path in sorted(RESULTS_DIR.glob("13g_runs*.json")):
        store.update(json.loads(path.read_text(encoding="utf-8")))
    return store


def save_store(store, kind):
    own = {k: v for k, v in store.items() if k.split(":")[0] == kind}
    _store_path(kind).write_text(
        json.dumps(own, ensure_ascii=False, indent=1), encoding="utf-8"
    )


def run_jobs(store, jobs):
    if not jobs:
        return
    ensure_quota({MODEL: sum(EST_TOKENS[d] for _, d, *_ in jobs)}, margin=1.3)
    for key, design, kind, task in jobs:
        print(f"== {key}", flush=True)
        try:
            if kind == "coding":
                record = run_coding(design, MODEL, task, key)
            else:
                names = w13e.NO_IMPACT if kind == "wide_noimpact" else None
                record = run_qa(design, MODEL, task, names)
        except Exception as e:  # noqa: BLE001 - keep the batch going
            record = {"error": f"{type(e).__name__}: {str(e)[:300]}", "model": MODEL}
        store[key] = record
        save_store(store, kind)
        if "error" in record:
            print(f"   -> {record['error']}", flush=True)
        elif kind == "coding":
            print(
                f"   -> first={record['first_pass']} final={record['passed']} review={record['review'] and record['review']['ok']} "
                f"files={record['files']} tok={record['prompt_tokens']} s={record['seconds']}",
                flush=True,
            )
        else:
            if kind == "read":
                g = grade_read(task, record["answer"])
                summary = f"accuracy={g['accuracy']:.2f} wrong={[_display(q) for q in g['wrong']]}"
            elif kind.startswith("wide"):
                g = grade_wide(task, record["answer"])
                summary = (
                    f"loc_recall={g['location_recall']:.2f} bad={g['bad_locations']}"
                )
            else:
                summary = f"correct={grade_hard(task, record['answer'], len(record['tool_calls']))}"
            print(
                f"   -> delegations={record['delegations']} subs={len(record['subs'])} {summary} "
                f"tok={record['prompt_tokens']} s={record['seconds']} peak={record['main_peak_input']}",
                flush=True,
            )


def plan_jobs(store, pilot):
    wide = build_wide_tasks()
    read = build_read_tasks()
    narrow = build_hard_tasks()
    coding = cs.CODING_TASKS
    wr, nr, cr = (1, 1, 1) if pilot else (WIDE_RUNS, NARROW_RUNS, CODING_RUNS)
    if pilot:
        wide, read, narrow, coding = (
            wide[:1],
            read[2:],
            [t for t in narrow if t["id"] == "h02"],
            [coding[3]],
        )
    jobs = []
    for kind, tasks in (("wide", wide), ("wide_noimpact", wide), ("read", read)):
        for t in tasks:
            for d in ("A", "F", "D"):
                jobs += [
                    (f"{kind}:{d}:{t['id']}:{n}", d, kind, t) for n in range(1, wr + 1)
                ]
    for t in narrow:
        jobs += [
            (f"narrow:D:{t['id']}:{n}", "D", "narrow", t) for n in range(1, nr + 1)
        ]
    for t in coding:
        for d in ("S", "SR", "CR"):
            jobs += [
                (f"coding:{d}:{t['id']}:{n}", d, "coding", t) for n in range(1, cr + 1)
            ]
    return [j for j in jobs if "error" in store.get(j[0], {"error": "not run"})]


# ---------- report ----------
def _records(store, prefix):
    return [
        (k, v) for k, v in store.items() if k.startswith(prefix) and "error" not in v
    ]


def report(lines, store):
    wide = {t["id"]: t for t in build_wide_tasks()}
    for kind, title in (
        ("wide", "## Part B: wide tasks (4 independent change points each), all tools"),
        (
            "wide_noimpact",
            "## Part B2: wide tasks without get_impact (walk the callers hop by hop)",
        ),
    ):
        wide_table(lines, store, wide, kind, title)
    read_table(lines, store)
    report_rest(lines, store)


def read_table(lines, store):
    read = {t["id"]: t for t in build_read_tasks()}
    lines += [
        "## Part B3: read-heavy tasks (direct raises of 16 / 16 / 32 / ~90 functions)",
        "",
        "| task | design | correct | function accuracy | delegated runs | sub-agents | model calls | prompt tok | out tok | seconds (mean) | main peak input (mean) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for tid, task in read.items():
        for d, label in (
            ("A", "A single"),
            ("F", "F fixed fan-out"),
            ("D", "D dynamic delegate"),
        ):
            recs = _records(store, f"read:{d}:{tid}:")
            if not recs:
                continue
            n = len(recs)
            grades = [grade_read(task, v["answer"]) for _, v in recs]
            lines.append(
                f"| {tid} | {label} | {sum(g['correct'] for g in grades)}/{n} | {sum(g['accuracy'] for g in grades) / n:.2f} | "
                f"{sum(1 for _, v in recs if v['delegations'])}/{n} | {sum(len(v['subs']) for _, v in recs)} | "
                f"{sum(v['model_calls'] for _, v in recs)} | {sum(v['prompt_tokens'] for _, v in recs)} | "
                f"{sum(v['completion_tokens'] for _, v in recs)} | {sum(v['seconds'] for _, v in recs) / n:.0f} | "
                f"{sum(v['main_peak_input'] for _, v in recs) / n:.0f} |"
            )
    lines += ["", "Per run:", ""]
    for k, v in sorted(_records(store, "read:")):
        g = grade_read(read[k.split(":")[2]], v["answer"])
        lines.append(
            f"- {k}: accuracy={g['accuracy']:.2f} wrong={[_display(q) for q in g['wrong']]} missing_rows={len(g['missing_rows'])} "
            f"delegations={v['delegations']} subs={len(v['subs'])} tok={v['prompt_tokens']} s={v['seconds']}"
        )
    lines.append("")


def wide_table(lines, store, wide, kind, title):
    lines += [
        title,
        "",
        "| design | correct | name recall | location recall | bad locations (answers) | delegated runs | sub-agents | model calls | prompt tok | out tok | seconds (mean) | main peak input (mean) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for d, label in (
        ("A", "A single"),
        ("F", "F fixed fan-out"),
        ("D", "D dynamic delegate"),
    ):
        recs = _records(store, f"{kind}:{d}:")
        if not recs:
            continue
        grades = [
            (wide[k.split(":")[2]], v, grade_wide(wide[k.split(":")[2]], v["answer"]))
            for k, v in recs
        ]
        name_recall = sum(
            1 - len(g["missing_names"]) / len(t["affected"]) for t, _, g in grades
        ) / len(grades)
        n = len(recs)
        lines.append(
            f"| {label} | {sum(g['correct'] for *_, g in grades)}/{n} | {name_recall:.2f} | "
            f"{sum(g['location_recall'] for *_, g in grades) / n:.2f} | {sum(1 for *_, g in grades if g['bad_locations'])}/{n} | "
            f"{sum(1 for _, v in recs if v['delegations'])}/{n} | {sum(len(v['subs']) for _, v in recs)} | "
            f"{sum(v['model_calls'] for _, v in recs)} | {sum(v['prompt_tokens'] for _, v in recs)} | "
            f"{sum(v['completion_tokens'] for _, v in recs)} | {sum(v['seconds'] for _, v in recs) / n:.0f} | "
            f"{sum(v['main_peak_input'] for _, v in recs) / n:.0f} |"
        )
    lines += ["", "Per run:", ""]
    for k, v in sorted(_records(store, f"{kind}:")):
        g = grade_wide(wide[k.split(":")[2]], v["answer"])
        lines.append(
            f"- {k}: correct={g['correct']} loc_recall={g['location_recall']:.2f} missing_names={[_display(q) for q in g['missing_names']]} "
            f"bad={g['bad_locations']} delegations={v['delegations']} subs={len(v['subs'])} tok={v['prompt_tokens']} s={v['seconds']}"
        )
    lines.append("")


def report_rest(lines, store):
    narrow = {t["id"]: t for t in build_hard_tasks()}
    e_store = w13e.load_store()
    lines += [
        "## Part C: dynamic delegate on the narrow hard_tasks (vs 13e react)",
        "",
        "| design | correct | runs that delegated | sub-agents | unknown symbols (answers) | model calls | prompt tok | seconds (mean) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    d_recs = _records(store, "narrow:D:")
    keys = {(k.split(":")[2], k.split(":")[3]) for k, _ in d_recs}
    react = [
        (f"react:{MODEL}:{tid}:{n}", e_store.get(f"react:{MODEL}:{tid}:{n}"))
        for tid, n in sorted(keys)
    ]
    for label, recs in (
        ("A 13e react", [(k, v) for k, v in react if v]),
        ("D dynamic delegate", d_recs),
    ):
        if not recs:
            continue
        n = len(recs)
        ok = sum(
            grade_hard(narrow[k.split(":")[2]], v["answer"], len(v["tool_calls"]))
            for k, v in recs
        )
        lines.append(
            f"| {label} | {ok}/{n} | {sum(1 for _, v in recs if v.get('delegations'))}/{n} | "
            f"{sum(len(v.get('subs', [])) for _, v in recs)} | {sum(1 for _, v in recs if w13f.unknown_symbols(v['answer']))}/{n} | "
            f"{sum(v['model_calls'] for _, v in recs)} | {sum(v['prompt_tokens'] for _, v in recs)} | "
            f"{sum(v['seconds'] for _, v in recs) / n:.0f} |"
        )
    for k, v in sorted(d_recs):
        if v["delegations"]:
            lines.append(
                f"- {k} delegated: {[s['instruction'][:80] for s in v['subs']]}"
            )
    lines.append("")

    coding = {t["id"]: t for t in cs.CODING_TASKS}
    lines += [
        "## Part D: coding tasks (hidden tests)",
        "",
        "| design | task | passed | first draft passed | out-of-scope files | review OK / PROBLEMS | revised: fixed / broke / no change | model calls | prompt tok | seconds (mean) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for d, label in (
        ("S", "S single"),
        ("SR", "SR single + self-review"),
        ("CR", "CR coder + reviewer"),
    ):
        for tid in coding:
            recs = _records(store, f"coding:{d}:{tid}:")
            if not recs:
                continue
            n = len(recs)
            reviews = [v["review"] for _, v in recs if v["review"]]
            revised = [v for _, v in recs if v["revised"]]
            lines.append(
                f"| {label} | {tid} | {sum(v['passed'] for _, v in recs)}/{n} | {sum(v['first_pass'] for _, v in recs)}/{n} | "
                f"{sum(1 for _, v in recs if v['out_of_scope'])} | "
                f"{(str(sum(r['ok'] for r in reviews)) + ' / ' + str(sum(not r['ok'] for r in reviews))) if reviews else '-'} | "
                f"{sum(1 for v in revised if v['passed'] and not v['first_pass'])} / {sum(1 for v in revised if v['first_pass'] and not v['passed'])} / "
                f"{sum(1 for v in revised if v['passed'] == v['first_pass'])} | "
                f"{sum(v['model_calls'] for _, v in recs)} | {sum(v['prompt_tokens'] for _, v in recs)} | "
                f"{sum(v['seconds'] for _, v in recs) / n:.0f} |"
            )
    lines += ["", "Per run:", ""]
    for k, v in sorted(_records(store, "coding:")):
        review = v["review"] and ("OK" if v["review"]["ok"] else "PROBLEMS")
        lines.append(
            f"- {k}: first={v['first_pass']} final={v['passed']} review={review} files={v['files']} "
            f"out_of_scope={v['out_of_scope']} fail={'' if v['passed'] else v['output'][-150:]!r}"
        )
    errors = [k for k, v in store.items() if "error" in v]
    lines += ["", f"Errors: {errors}", ""]


# ---------- cross-check on other models ----------
# Chosen after the SCNet runs (2026-12-11), by remaining free quota and by which results decide the conclusions:
# wide_noimpact (the A / F / D gap) and the coding tasks where review mattered (c4, c5). A CR record also holds the
# coder's first draft, so it gives the S result for free. True = thinking on, "low" = thinking with reasoning_effort=low.
XVAL = {
    "glm-5.4": (
        True,  # Bailian glm-5.4 only runs with thinking (week 12)
        [("wide_noimpact", d, t) for t in ("W4", "W3") for d in ("A", "D", "F")],
    ),
    "qwen4-max": (False, [("wide_noimpact", d, "W4") for d in ("A", "D", "F")]),
    "kimi-k3.1-pro": (
        "low",  # kimi skips tools with thinking off (week12 notes §9.3)
        # W3 F added after the first results: F was fine on qwen4-max / glm W4, unlike SCNet
        [("coding", "CR", "c5")]
        + [("wide_noimpact", d, "W3") for d in ("F", "A", "D")],
    ),
    "ark/deepseek-v4-pro": (False, [("coding", "CR", "c4")]),
}
# SCNet means per run (prompt + output); thinking models get x1.5
XVAL_EST = {
    ("wide_noimpact", "A"): 16_000,
    ("wide_noimpact", "D"): 35_000,
    ("wide_noimpact", "F"): 63_000,
}
XVAL_EST_CODING = {"c4": 260_000, "c5": 95_000}


def _safe(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9.-]", "_", model)


def _xval_path(model: str) -> Path:
    return RESULTS_DIR / f"13g_xval_{_safe(model)}.json"


def load_xval(model: str) -> dict:
    path = _xval_path(model)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def xval_llm(model: str):
    thinking = XVAL[model][0]
    if isinstance(thinking, str):
        return chat_model(model, thinking=True, reasoning_effort=thinking)
    return chat_model(model, thinking=thinking)


def run_xval(model: str, margin: float):
    thinking, jobs = XVAL[model]
    store = load_xval(model)
    todo = [
        j
        for j in jobs
        if "error" in store.get(":".join(j) + ":1", {"error": "not run"})
    ]
    if not todo:
        return
    factor = 1.5 if thinking else 1.0
    need = sum(
        XVAL_EST_CODING[t] if k == "coding" else XVAL_EST[(k, d)] for k, d, t in todo
    )
    ensure_quota({model: need * factor}, margin=margin)
    wide = {t["id"]: t for t in build_wide_tasks()}
    coding = {t["id"]: t for t in cs.CODING_TASKS}
    global chat_model_override
    for kind, design, tid in todo:
        key = f"{kind}:{design}:{tid}:1"
        print(f"== {model} {key}", flush=True)
        chat_model_override = xval_llm(model)
        try:
            if kind == "coding":
                record = run_coding(
                    design, model, coding[tid], f"xval_{_safe(model)}_{key}"
                )
            else:
                record = run_qa(design, model, wide[tid], w13e.NO_IMPACT)
        except Exception as e:  # noqa: BLE001 - keep the batch going
            record = {"error": f"{type(e).__name__}: {str(e)[:300]}", "model": model}
        finally:
            chat_model_override = None
        store[key] = record
        _xval_path(model).write_text(
            json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        if "error" in record:
            print(f"   -> {record['error']}", flush=True)
        elif kind == "coding":
            print(
                f"   -> first={record['first_pass']} final={record['passed']} review={record['review'] and record['review']['ok']} "
                f"tok={record['prompt_tokens']}+{record['completion_tokens']} s={record['seconds']}",
                flush=True,
            )
        else:
            g = grade_wide(wide[tid], record["answer"])
            print(
                f"   -> correct={g['correct']} loc_recall={g['location_recall']:.2f} bad={len(g['bad_locations'])} "
                f"delegations={record['delegations']} tok={record['prompt_tokens']}+{record['completion_tokens']} s={record['seconds']}",
                flush=True,
            )


def xval_report(lines):
    scnet = load_store()
    wide = {t["id"]: t for t in build_wide_tasks()}
    lines += [
        "## Cross-check on other models (1 run each; SCNet-Max = 3 runs for comparison)",
        "",
        "| model | job | result | SCNet-Max on the same job | prompt + out tok |",
        "|---|---|---|---|---|",
    ]
    for model, (_, jobs) in XVAL.items():
        store = load_xval(model)
        for kind, design, tid in jobs:
            key = f"{kind}:{design}:{tid}:1"
            v = store.get(key)
            ref = [scnet.get(f"{kind}:{design}:{tid}:{n}") for n in (1, 2, 3)]
            ref = [r for r in ref if r and "error" not in r]
            if kind == "coding":
                res = (
                    "ERROR"
                    if v and "error" in v
                    else f"draft {'pass' if v['first_pass'] else 'FAIL'} → final {'pass' if v['passed'] else 'FAIL'}, review {'OK' if v['review']['ok'] else 'PROBLEMS'}"
                    if v
                    else "-"
                )
                refs = f"draft {sum(r['first_pass'] for r in ref)}/{len(ref)}, final {sum(r['passed'] for r in ref)}/{len(ref)}"
            else:
                if v and "error" not in v:
                    g = grade_wide(wide[tid], v["answer"])
                    res = f"{'correct' if g['correct'] else 'wrong'}, loc recall {g['location_recall']:.2f}, bad locs {len(g['bad_locations'])}, delegated {v['delegations']}"
                else:
                    res = "ERROR" if v else "-"
                gs = [grade_wide(wide[tid], r["answer"]) for r in ref]
                refs = f"{sum(g['correct'] for g in gs)}/{len(gs)} correct, loc recall {sum(g['location_recall'] for g in gs) / max(len(gs), 1):.2f}"
            tok = (
                f"{v['prompt_tokens']}+{v['completion_tokens']}"
                if v and "error" not in v
                else "-"
            )
            lines.append(f"| {model} | {key} | {res} | {refs} | {tok} |")
    lines.append("")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "offline"
    if mode == "xval":
        # python 13g_dynamic_multi_agent.py xval <model> [margin]  /  xval report
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        lines = [f"# 13g cross-check — {datetime.now(UTC):%Y-%m-%d %H:%M} UTC", ""]
        if sys.argv[2] != "report":
            run_xval(sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 1.3)
        xval_report(lines)
        with REPORT_PATH.open("a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print("\n".join(lines))
        return
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# 13g dynamic multi-agent — {mode} ({datetime.now(UTC):%Y-%m-%d %H:%M} UTC)",
        "",
    ]
    if mode == "offline":
        part_a(lines)
    else:
        store = load_store()
        if mode in ("pilot", "full"):
            kinds = sys.argv[
                2:
            ]  # e.g. full coding read: run only these kinds (one process per kind)
            jobs = plan_jobs(store, pilot=mode == "pilot")
            run_jobs(store, [j for j in jobs if not kinds or j[2] in kinds])
            store = load_store()
        report(lines, store)
    with REPORT_PATH.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()


# === 讲给我听(用自己的话回答, 参考答案在 docs/notes.md §7.9) ===
# 1. 广度型题里 F(固定 fan-out)比 D(动态委派)差很多, 错误主要出在哪一步? 为什么 D 的子 Agent 没有这个问题?
# 2. 子 Agent 是并行跑的, 为什么 F 的墙钟时间反而是 A 的 4-6 倍?
# 3. 读源码型题里多 Agent 省下的是什么? 为什么 R1 上 F 更贵、R4 上 F 更省?
# 4. 写代码题里"自查一轮"和"独立 reviewer"各有什么好处? 这次的数据能区分它们吗?
# 5. 动态派生和固定拓扑的区别是什么? 用 Part C 和 R1-R4 的委派次数说明
