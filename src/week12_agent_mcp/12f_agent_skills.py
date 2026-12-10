"""
第12周 - 任务 f: Agent Skills —— SKILL.md + 按需加载(progressive disclosure), 和全量 prompt 对比

基于 12a 的 create_agent + 代码库工具扩展。为北极星产品写 4 个 skill(skills/ 目录):
change-impact-report(变更影响分析报告)、api-usage-answer(用法问答)、release-history(版本历史与迁移)、test-plan(测试计划)。
加载器在 framework/skills.py。

=== 本任务完成后你需要掌握的 ===

1. Skill = 某类任务"应该怎么做"的封装(步骤 + 输出格式 + 参考资料), 不是新能力; 能力仍然来自工具
2. progressive disclosure(渐进式披露)的三层:
   - 目录(名字 + 一句描述)常驻 system prompt, 每个 skill 几十个 token
   - 说明(SKILL.md 正文)在模型判断"这个任务用得上"时才加载(load_skill)
   - 参考文件在说明里指到时才读(read_skill_file)
   描述决定了模型能不能找到它: 要写清"什么时候用"和"什么时候不用"
3. 分层(北极星对齐):
   - Tool: 单个动作(get_impact)
   - MCP: 把工具 / 资源用标准协议暴露出去
   - Skill: 某类任务怎么做(先查什么、再查什么、报告长什么样)
   - Workflow: 写死的流程(第 9 周的 LCEL 链)
   - Agent: 运行时决定下一步做什么
4. Kiro 的 skill 就是这个模式: system prompt 里只有 skill 目录, 匹配到任务时用 load_resource 加载正文

=== 本任务不需要关心的 ===

- Skill 的自动生成和进化(外部材料 MUSE-Autoskill 的"创建 -> 测试 -> 记忆 -> 精炼")-> 只了解概念
- skill 很多时怎么选(和工具很多是同一个问题)-> 12g

=== 练习 ===

5 道题(2 道影响分析、1 道用法、1 道版本历史、1 道不需要 skill), 3 种配置, kimi-k3.1-pro 关思考:
- none: 没有 skill, 只有工具和基础 system prompt
- full: 4 个 skill 的正文全部拼进 system prompt
- on_demand: system prompt 里只有目录, 加 load_skill / read_skill_file 两个工具
看: 格式是否符合 skill 的要求(影响报告的 5 个固定标题和可信程度标注、用法答案的"来源:"行、版本历史的时间线表)、
on_demand 有没有加载对的 skill、prompt token 总量、耗时

运行: python 12f_agent_skills.py
结果追加到 devenv_temp/test_results/week12/12f_skills.md; 运行记录存在同目录的 12f_runs.json(重跑不再花钱)

=== 实际完成情况(2026-12-10) ===

- 没有 skill: 内容 5/5 都对, 格式 0/4; full / on_demand 格式都 4/4
- on_demand 加载对的 skill 5/5(不需要的题没加载); full 下 s3 没查文档就照格式写了"来源:", 出处没有证据
- 每次调用的 prompt token full 2909 -> on_demand 2440, 但 on_demand 多 4 次模型调用, 总量反而多 8%(只有 4 个 skill)
- 第三层参考文件这次没被用到
- 用开思考的 kimi(方舟, reasoning_effort=low)补跑: 格式 0/4 -> 4/4 和选对 5/5 不变; full 下 s3 也查了文档(三种配置都 4/4 有证据),
  "full 会跳过证据"是关思考的现象; 总 token on_demand 比 full 少 38%(和关思考那次相反, 单次运行分不出高下)
- 详见 docs/notes.md §6

=== 提示 ===

- 格式检查是确定性的(看有没有那几个标题 / 那一行), 不需要评委模型; 内容对不对另看关键词
- 先只跑 1 道题试一下(12e 的教训: 先确认不会撞上限再放量)
"""

import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import tiktoken
from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
)
from langchain_core.messages import AIMessage, HumanMessage

from framework.free_models import ensure_quota
from framework.lc import chat_model
from framework.skills import SkillLibrary
from week12_agent_mcp.adapters import business_error_middleware, to_langchain

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week12"
STORE_PATH = RESULTS_DIR / "12f_runs.json"
REPORT_PATH = RESULTS_DIR / "12f_skills.md"
MODEL = "kimi-k3.1-pro"
# (model, thinking, store-key prefix); the second row was added after week12 notes §9.3
MODELS = [("kimi-k3.1-pro", False, ""), ("ark/kimi-k3.1-pro", "low", "ark-thinking|")]
ENC = tiktoken.get_encoding("o200k_base")
LIBRARY = SkillLibrary(HERE / "skills")
CODE_TOOLS = [
    "search_docs",
    "find_symbol",
    "read_source",
    "get_callers",
    "get_callees",
    "get_impact",
]
IMPACT_HEADINGS = [
    "## 改动点",
    "## 确认影响",
    "## 推测影响",
    "## 静态分析盲区",
    "## 建议测试",
]

BASE = (
    "你是 httpx 0.29.0 代码库助手。涉及 httpx 的事实必须先用工具查, 结论只依据工具结果; "
    "调用关系区分 confirmed / inferred; 查不到就如实说。和 httpx 无关的一般性问题直接回答。用中文回答。"
)


def system_prompt(config: str) -> str:
    if config == "none":
        return BASE
    if config == "full":
        return f"{BASE}\n\n下面是各类任务的做法说明, 任务符合时按对应说明做:\n\n{LIBRARY.full_prompt()}"
    return (
        f"{BASE}\n\n可用的 skill(任务和描述相符时, 先用 load_skill 加载说明再做; 都不相符就不加载):\n"
        f"{LIBRARY.catalogue()}"
    )


TASKS = [
    {
        "id": "s1",
        "skill": "change-impact-report",
        "question": "我打算修改 httpx 的 Timeout 类构造函数里的参数校验, 帮我做一份变更影响分析。",
        "keywords": ["BaseClient.__init__", "_set_timeout"],
    },
    {
        "id": "s2",
        "skill": "change-impact-report",
        "question": "评估一下修改 BaseClient._merge_url 的风险。",
        "keywords": ["build_request"],
    },
    {
        "id": "s3",
        "skill": "api-usage-answer",
        "question": "httpx 怎么给一个客户端发出的所有请求统一加上同一个 header?",
        "keywords": ["headers"],
    },
    {
        "id": "s4",
        "skill": "release-history",
        "question": "proxies 参数是什么时候废弃、什么时候删除的? 现在应该怎么写?",
        "keywords": ["0.26", "0.28", "proxy"],
    },
    {
        "id": "s5",
        "skill": None,
        "question": "用一句话解释什么是调用图(call graph)。",
        "keywords": [],
    },
]
CONFIGS = ["none", "full", "on_demand"]


def format_ok(task, answer: str) -> bool | None:
    skill = task["skill"]
    if skill == "change-impact-report":
        return all(h in answer for h in IMPACT_HEADINGS) and any(
            w in answer for w in ["（确认）", "（推测）", "（需要验证）"]
        )
    if skill == "api-usage-answer":
        return (
            "```python" in answer
            and any(
                line.strip().startswith("来源:") or line.strip().startswith("来源：")
                for line in answer.splitlines()
            )
            and "docs/" in answer
        )
    if skill == "release-history":
        return "| 版本" in answer and "迁移" in answer
    return None


def evidence_calls(record) -> list[str]:
    """Tool calls that fetch evidence (loading a skill is not evidence)."""
    return [
        n for n in record["tool_calls"] if n not in ("load_skill", "read_skill_file")
    ]


def run(task, config, model=MODEL, thinking=False) -> dict:
    tools = to_langchain(CODE_TOOLS) + (
        LIBRARY.as_tools() if config == "on_demand" else []
    )
    agent = create_agent(
        chat_model(model, thinking=True, reasoning_effort=thinking)
        if isinstance(thinking, str)
        else chat_model(model, thinking=thinking),
        tools,
        system_prompt=system_prompt(config),
        middleware=[
            ToolCallLimitMiddleware(run_limit=12, exit_behavior="continue"),
            ModelCallLimitMiddleware(run_limit=16, exit_behavior="end"),
            business_error_middleware(),
        ],
    )
    start = time.perf_counter()
    out = agent.invoke({"messages": [HumanMessage(task["question"])]})
    seconds = time.perf_counter() - start
    ai = [m for m in out["messages"] if isinstance(m, AIMessage)]
    usage = [m.usage_metadata or {} for m in ai]
    calls = [(c["name"], c["args"]) for m in ai for c in m.tool_calls]
    return {
        "model": model,
        "thinking": thinking,
        "answer": ai[-1].content if ai and not ai[-1].tool_calls else "",
        "tool_calls": [n for n, _ in calls],
        "skills_loaded": [a.get("name") for n, a in calls if n == "load_skill"],
        "skill_files_read": [a.get("path") for n, a in calls if n == "read_skill_file"],
        "model_calls": len(ai),
        "prompt_tokens": sum(u.get("input_tokens", 0) for u in usage),
        "completion_tokens": sum(u.get("output_tokens", 0) for u in usage),
        "seconds": round(seconds, 1),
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


def main(only=None):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    store = load_store()
    tasks = [t for t in TASKS if only is None or t["id"] == only]
    todo = [
        (m, t, c)
        for m in MODELS
        for t in tasks
        for c in CONFIGS
        if f"{m[2]}{c}:{t['id']}" not in store
    ]
    if todo:
        estimates = {}
        for (model, _, _), _, _ in todo:
            estimates[model] = estimates.get(model, 0) + 15_000
        ensure_quota(estimates)
    for (model, thinking, prefix), t, c in todo:
        print(f"== {model} {thinking} {c} {t['id']}")
        store[f"{prefix}{c}:{t['id']}"] = run(t, c, model, thinking)
        save_store(store)
        r = store[f"{prefix}{c}:{t['id']}"]
        print(
            f"   skills={r['skills_loaded']} calls={r['model_calls']} tok={r['prompt_tokens']} {r['answer'][:100]!r}"
        )
    if only:
        return

    lines = [
        f"# 12f agent skills ({datetime.now(UTC):%Y-%m-%d %H:%M} UTC)",
        "",
        "System prompt size (o200k_base tokens, approximate):",
        "",
        *[f"- {c}: {len(ENC.encode(system_prompt(c)))}" for c in CONFIGS],
        f"- one skill body on average: {sum(len(ENC.encode(s.body)) for s in LIBRARY.skills.values()) // len(LIBRARY.skills)}",
        "",
        "| model | config | format ok (4 skill tasks) | grounded (4 skill tasks) | keywords ok | right skill loaded | prompt tok | model calls | prompt tok / call | seconds |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for (model, thinking, prefix), c in [(m, c) for m in MODELS for c in CONFIGS]:
        recs = {t["id"]: store[f"{prefix}{c}:{t['id']}"] for t in TASKS}
        fmt = sum(
            bool(format_ok(t, recs[t["id"]]["answer"])) for t in TASKS if t["skill"]
        )
        grounded = sum(bool(evidence_calls(recs[t["id"]])) for t in TASKS if t["skill"])
        calls = sum(r["model_calls"] for r in recs.values())
        prompt = sum(r["prompt_tokens"] for r in recs.values())
        kw = sum(
            all(k.lower() in recs[t["id"]]["answer"].lower() for k in t["keywords"])
            for t in TASKS
        )
        right = (
            f"{sum((recs[t['id']]['skills_loaded'] == [t['skill']]) if t['skill'] else not recs[t['id']]['skills_loaded'] for t in TASKS)}/{len(TASKS)}"
            if c == "on_demand"
            else "-"
        )
        lines.append(
            f"| {model} (thinking {thinking}) | {c} | {fmt}/4 | {grounded}/4 | {kw}/{len(TASKS)} | {right} | "
            f"{prompt} | {calls} | {prompt // calls} | "
            f"{sum(r['seconds'] for r in recs.values()):.0f} |"
        )
    lines += ["", "Per task:", ""]
    for t in TASKS:
        lines.append(f"- {t['id']} ({t['skill']}): {t['question']}")
        for (model, thinking, prefix), c in [(m, c) for m in MODELS for c in CONFIGS]:
            r = store[f"{prefix}{c}:{t['id']}"]
            lines.append(
                f"  - {model}/{thinking}/{c}: format={format_ok(t, r['answer'])} skills={r['skills_loaded']} files={r['skill_files_read']} "
                f"calls={r['model_calls']} tok={r['prompt_tokens']} tools={r['tool_calls']}"
            )
    lines.append("")
    with REPORT_PATH.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)


# === 讲给我听(用自己的话回答, 参考答案在 docs/notes.md §6) ===
# 1. Skill 和 Tool 的区别是什么? change-impact-report 这个 skill 自己能"做"什么?
# 2. on_demand 比 full 省的是哪部分 token? 什么情况下反而更贵?
# 3. 模型怎么"发现"该用哪个 skill? 如果 s3 加载错了 skill, 你会改哪里?
# 4. 为什么 skill 的参考文件要放到第三层, 而不是直接写进 SKILL.md?
# 5. 北极星产品里, 哪些东西适合做成 skill, 哪些应该写成 workflow 或工具?
