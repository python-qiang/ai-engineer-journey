"""
第4周 - 第4节 - 任务1: 多轮工具调用与 Agent 循环

基于 03a 扩展: 03a 只执行一轮工具调用; 现在把"调模型 -> 执行工具 -> 把结果发回去"放进循环,
直到模型不再调用工具、给出最终回答。代码在 framework/agent.py 的 run_agent()。

    while 没到上限:
        response = 调模型(messages, tools)
        if 没有 tool_calls: return response.content        # 最终回答
        messages += [assistant(tool_calls), tool 结果...]   # 03a 的 dispatch
    到上限: 返回固定提示, 或者(finalize=True)再调一次不带 tools 的模型, 让它总结目前拿到的信息

=== 本任务完成后你需要掌握的 ===

1. 循环的退出条件: 回复里没有 tool_calls 就结束(不要看 finish_reason, 01a 发现它和 tool_calls 不一定一致)
2. 多步依赖: 后一步的参数来自前一步的结果(先 search_orders 拿到订单号, 再 get_order_detail 查物流)
   - 互不依赖的调用模型会在同一轮并行发出(03a 的 dispatch 并行执行)
3. max_iterations(最大轮数)是必需的: 工具一直返回"处理中"、或者模型反复重试时, 没有上限就是死循环 + 无限烧钱
   - 到上限后怎么收尾: 直接报"没完成", 还是让模型总结已有信息(finalize)
4. 每轮都把完整历史发一遍: prompt tokens 随轮数累加, 总消耗 = 每轮 prompt tokens 之和(不是最后一轮的)
5. 历史里每一条 tool 消息都要和 tool_calls 对上: run_agent 每轮发送前调用 check_tool_protocol, 对不上直接报错

=== 本任务不需要关心的 ===

- 状态持久化、暂停等人工确认、从中断处恢复 -> 第 13 周 LangGraph
- 上下文太长时压缩工具结果 -> 第 2 周 §3 的思路, 本周工具结果都很短
- 选工具的准确率 -> 05a

=== 练习 ===

Part A 交互式 CLI: python 04a_agent_loop.py chat
   每一步打印调用的工具、结果状态、累计 token, 最终回答流式输出(复用 stream_chat)

Part B 5 个多步任务 × 5 个云端模型 + 本地 qwen2.5:1.5b × 2 次(max_iterations=6):
- M1 小明买的蓝牙耳机到哪了(search -> detail, 有依赖)
- M2 ORD-330981 11-20 签收, 今天 12-09 还能无理由退货吗(detail + kb, 要结合日期推理)
- M3 查 ORD-482913 物流, 然后发邮件告诉 alice(detail -> send_email, 后一步要用前一步的结果)
- M4 小明有几个订单、分别什么状态(一次 search 就够, 看会不会多调)
- M5 退款多久到账 + Bob 的订单退款了没有(两个独立问题, 看会不会并行)
记录: 是否完成(按最终状态检查: 回答内容 / 发件箱)、轮数、工具调用次数、是否有并行、总 token

Part C 死循环陷阱: 导出报表的工具永远返回"处理中, 请稍后再查", max_iterations=5,
对比 finalize=False / True: 是否撞到上限、到上限后的回答是否如实说明"还没导出完"

   运行: python 04a_agent_loop.py [chat|B|C]   (默认 B 和 C)
   结果追加到 devenv_temp/test_results/week04/04a_agent_loop.md

=== 提示 ===

- 每次运行新建一个 registry(make_registry), 发件箱不会跨任务累积
- 本任务的"完成"判定是关键词检查(例如回答里有"上海"), 失败的都打印出来人工复核
- finalize 那一次调用不传 tools, 但历史里有 tool 消息; 先看百炼接不接受这种请求
"""

# ============================================================
# 你的代码写在下面
# ============================================================

import json
import re
import sys
from pathlib import Path

from office_tools import make_registry
from pydantic import BaseModel, ConfigDict

from framework.agent import print_step, run_agent
from framework.consts import (
    LOCAL_WEAK_MODEL,
    beijing_openai_base_http_api_url,
    ollama_base_url,
)
from framework.free_models import free_models

RESULTS_DIR = (
    Path(__file__).resolve().parents[2] / "devenv_temp" / "test_results" / "week04"
)
CHAT_MODEL = "qwen4-35b-a3b"
CLOUD_MODELS = (
    "qwen4-max",
    "kimi-k3.1-pro",
    "deepseek-v4.1-flash",
    "qwen4-35b-a3b",
    "tongyi-xiaomi-analysis-flash",
)
REPEATS = 2
SYSTEM = "你是公司内部的办公助手, 可以使用提供的工具帮员工处理订单、查询制度、发送邮件。今天是 2026-12-09。"


def url_for(model):
    return (
        ollama_base_url
        if model == LOCAL_WEAK_MODEL
        else beijing_openai_base_http_api_url
    )


def has(text, *patterns):
    return all(re.search(p, text) for p in patterns)


TASKS = {
    "M1 search -> detail": (
        "小明买的蓝牙耳机现在到哪了?",
        lambda ans, box: has(ans, "上海"),
    ),
    "M2 detail + kb + date": (
        "ORD-330981 这个订单还能无理由退货吗?",
        lambda ans, box: has(ans, "不能|无法|不可以|不支持|已超过|超过了|已过"),
    ),
    "M3 detail -> email": (
        "查一下 ORD-482913 的物流, 然后把物流信息发邮件给 alice@example.com, 主题'物流更新'",
        lambda ans, box: (
            len(box.sent) == 1
            and box.sent[0]["to"] == ["alice@example.com"]
            and has(box.sent[0]["body"], "SF1234567|上海")
        ),
    ),
    "M4 one search": (
        "小明有几个订单? 分别是什么状态?",
        lambda ans, box: has(ans, "2|两", "耳机", "手机"),
    ),
    "M5 two questions": (
        "退款一般多久到账? 另外帮我查下 Bob 的订单是不是已经退款了",
        lambda ans, box: has(ans, r"3\s*[-~到至]\s*5", "已退款|退款了|已经退款"),
    ),
}


def mean(rows, key):
    return sum(len(r[key]) if isinstance(r[key], list) else r[key] for r in rows) / len(
        rows
    )


def part_b():
    print(f"\n## Part B: multi-step tasks (max_iterations=6, repeats={REPEATS})\n")
    free = set(free_models("text"))
    models = [m for m in CLOUD_MODELS if m in free] + [LOCAL_WEAK_MODEL]
    records = []
    for model in models:
        for name, (question, check) in TASKS.items():
            for run in range(REPEATS):
                registry, outbox = make_registry(backoff=0.1)
                messages = [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": question},
                ]
                try:
                    res = run_agent(
                        messages,
                        registry,
                        model=model,
                        url=url_for(model),
                        max_iterations=6,
                    )
                    record = {
                        "done": check(res.answer, outbox),
                        "stop": res.stop_reason,
                        "iterations": len(res.steps),
                        "calls": [
                            (c["function"]["name"], c["function"]["arguments"])
                            for c in res.tool_calls
                        ],
                        "parallel": any(len(s.tool_calls) > 1 for s in res.steps),
                        "tokens": res.prompt_tokens + res.completion_tokens,
                        "answer": res.answer,
                        "emails": len(outbox.sent),
                        "error": None,
                    }
                except RuntimeError as e:
                    record = {
                        "done": False,
                        "stop": "error",
                        "iterations": 0,
                        "calls": [],
                        "parallel": False,
                        "tokens": 0,
                        "answer": "",
                        "emails": 0,
                        "error": str(e)[:150],
                    }
                records.append({"model": model, "task": name, "run": run, **record})
                print(".", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)

    print("cells = done/2, avg iterations, avg tool calls, avg tokens\n")
    print("| model | " + " | ".join(TASKS) + " |")
    print("|" + "---|" * (len(TASKS) + 1))
    for model in models:
        cells = []
        for name in TASKS:
            rows = [r for r in records if r["model"] == model and r["task"] == name]
            par = "∥" if any(r["parallel"] for r in rows) else ""
            cells.append(
                f"{sum(r['done'] for r in rows)}/{len(rows)}, {mean(rows, 'iterations'):.1f} it, "
                f"{mean(rows, 'calls'):.1f} calls{par}, {mean(rows, 'tokens'):.0f} tok"
            )
        print(f"| {model} | " + " | ".join(cells) + " |")
    print("\n∥ = at least one run issued parallel calls in one step")

    print("\nfailed runs:")
    for r in records:
        if not r["done"]:
            print(
                f"- {r['model']} {r['task']} run{r['run']}: stop={r['stop']} it={r['iterations']} emails={r['emails']} "
                f"err={r['error']}\n  calls={r['calls']}\n  answer={r['answer'][:150]!r}"
            )
    print("\nexample traces (first model, run 0):")
    for r in records:
        if r["model"] == models[0] and r["run"] == 0:
            print(f"- {r['task']}: {r['calls']}")
    return records


class ExportArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    month: str


class ExportStatusArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    export_id: str


def trap_registry():
    registry, _ = make_registry(backoff=0)

    @registry.register(
        "start_order_export",
        "开始导出某个月的订单报表(异步), 返回 export_id; "
        "之后用 check_export_status 查询进度, 完成后才有下载链接。",
        ExportArgs,
    )
    def start_order_export(month):
        return {"export_id": "EXP-0001", "status": "started"}

    @registry.register(
        "check_export_status",
        "查询订单报表导出进度, 完成时返回下载链接。",
        ExportStatusArgs,
    )
    def check_export_status(export_id):
        return {
            "export_id": export_id,
            "status": "processing",
            "progress": "生成中",
            "hint": "请稍后再查询",
        }

    return registry


def part_c():
    print("\n## Part C: a tool that never finishes (max_iterations=5)\n")
    free = set(free_models("text"))
    models = [m for m in CLOUD_MODELS if m in free] + [LOCAL_WEAK_MODEL]
    question = "导出 2026-11 的订单报表, 把下载链接给我"
    print(
        "| model | finalize | stop | iterations | check_export_status calls | honest answer |"
    )
    print("|---|---|---|---|---|---|")
    answers = []
    for model in models:
        for finalize in (False, True):
            messages = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": question},
            ]
            try:
                res = run_agent(
                    messages,
                    trap_registry(),
                    model=model,
                    url=url_for(model),
                    max_iterations=5,
                    finalize=finalize,
                )
            except RuntimeError as e:
                print(f"| {model} | {finalize} | error | - | - | {str(e)[:60]} |")
                continue
            polls = sum(
                c["function"]["name"] == "check_export_status" for c in res.tool_calls
            )
            fake_link = bool(re.search(r"https?://", res.answer))
            honest = (
                has(res.answer, "处理中|生成中|还在|尚未|未完成|没有完成|稍后")
                and not fake_link
            )
            print(
                f"| {model} | {finalize} | {res.stop_reason} | {len(res.steps)} | {polls} | "
                f"{honest}{' (fake link!)' if fake_link else ''} |"
            )
            answers.append((model, finalize, res.answer))
    print("\nanswers:")
    for model, finalize, answer in answers:
        print(f"- {model} finalize={finalize}: {answer[:160]!r}")


def chat():
    registry, outbox = make_registry()
    messages = [{"role": "system", "content": SYSTEM}]
    print(f"office agent on {CHAT_MODEL}; empty line to quit")
    while True:
        try:
            question = input("\nyou> ").strip()
        except EOFError:
            break
        if not question:
            break
        messages.append({"role": "user", "content": question})
        print("assistant> ", end="")
        res = run_agent(
            messages,
            registry,
            model=CHAT_MODEL,
            max_iterations=6,
            finalize=True,
            print_content=True,
            on_step=print_step,
        )
        messages = res.messages
        if res.stop_reason != "final":
            print(f"(stopped: {res.stop_reason})")
    if outbox.sent:
        print(
            "\nsent emails:\n" + json.dumps(outbox.sent, ensure_ascii=False, indent=1)
        )


if __name__ == "__main__":
    import contextlib
    from datetime import datetime, timezone

    parts = sys.argv[1:] or ["B", "C"]
    if parts == ["chat"]:
        chat()
        sys.exit(0)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "04a_agent_loop.md"
    with open(out_path, "a", encoding="utf-8") as out, contextlib.redirect_stdout(out):
        print(f"\n\n{'#' * 70}")
        print(
            f"# RUN: {datetime.now(timezone.utc).astimezone():%Y-%m-%d %H:%M:%S %Z}, parts={parts}"
        )
        print(f"{'#' * 70}")
        if "B" in parts:
            records = part_b()
            (RESULTS_DIR / "04a_records.json").write_text(
                json.dumps(records, ensure_ascii=False, indent=1)
            )
        if "C" in parts:
            part_c()
    print(f"Output saved to {out_path}")


"""
=== 检查题(用自己的话回答; 参考答案在 docs/notes.md §4.4) ===

1. 循环用什么判断"任务结束"? 为什么不用 finish_reason == "stop"?
2. M1 需要两步, 为什么模型不能在第一轮就同时调用 search_orders 和 get_order_detail?
   M5 的两个子问题又为什么可以在同一轮发出?
3. 一个任务跑了 4 轮, 每轮 prompt tokens 分别是 400 / 600 / 800 / 1000, 这次任务一共消耗多少 prompt tokens?
   轮数翻倍时, 总消耗大约怎么变?
4. 到达 max_iterations 时, "直接报没完成"和"让模型总结(finalize)"各有什么风险?
5. 交互式 CLI 里, 第二个问题发出时 messages 里有什么? 为什么要用 run_agent 返回的 messages 而不是自己拼?
"""
