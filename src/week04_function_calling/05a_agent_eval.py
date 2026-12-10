"""
第4周 - 第5节 - 任务1: 从 Function Calling 到 Agent —— 5 个工具的 Agent 评估与描述优化

基于 04a 扩展: 用 04a 的 run_agent 跑完整任务(不是 02a 那样只看第一轮), 工具换成 5 个通用工具(general_tools.py):
天气 / 计算器 / 当前时间 / 公司术语翻译 / 搜索。和 02a 不同, 这里的难点是"**工具 vs 模型自己的能力**":
模型自己也会算数、会翻译、"知道"很多事, 什么时候该用工具?

=== 本任务完成后你需要掌握的 ===

1. Agent = LLM + 工具 + 循环: 本周写的 stream_chat(tools) + ToolRegistry + run_agent 就是一个最简 Agent
   - 这就是 ReAct(Reasoning + Acting, 推理 + 行动)循环: 想 -> 调工具 -> 看结果 -> 再想
   - LangChain / LangGraph 的 Agent 封装的就是这些(第 9、12、13 周对照)
2. 该用工具而不用(under-calling)的典型: 现在几点、今天几号(模型不知道"现在")、需要精确的计算、训练数据之后的新信息
   不该用而用(over-calling)的典型: 普通翻译、简单常识、心算就够的加法
3. 描述优化的正确流程: 只看 dev(开发集)的失败改描述, 再在 holdout(留出集, 改描述时没看过的题)上验证
   - 第 2 周 05b 的教训: 在看过的题上提升明显, 换一批题提升会缩水
4. 当前方案的局限(第 13-15 周的动机): 没有状态持久化(进程退出就丢)、没有断点恢复、没有人工确认、
   没有可观测性(只有 print)、没有跨轮次的预算控制

=== 本任务不需要关心的 ===

- 真实的天气 / 搜索 API: 都是假数据, 固定结果才能判分
- LLM-as-Judge(用模型判分): 本任务用关键词判分, 第 16 周再做
- 工具很多时的工具检索 -> 第 12 周

=== 练习 ===

24 道题(dev 12 / holdout 12), 每类在 dev 和 holdout 各有一些:
计算(要精确)/ 时间(要知道"现在")/ 天气 / 公司术语 / 搜索新信息 / 不需要工具 / 多工具组合
- 第 1 步 dev: 用 D1(初版描述, 每个工具一句话)在 dev 上跑, 看失败案例
- 第 2 步: 只根据 dev 的失败写 D2(在下面的 D2 字典里, 注释写清每条改动针对的失败; 没失败的工具不改)
- 第 3 步 full: D1 / D2 都在 dev + holdout 上跑, 比较两边的提升
模型: qwen4-max、deepseek-v4.1-flash、qwen4-35b-a3b、tongyi-xiaomi-analysis-flash、本地 qwen2.5:1.5b
指标: answer_ok(最终回答对)/ tool_ok(用的工具集合在可接受范围内)/ under / over / 轮数 / token

   运行: python 05a_agent_eval.py dev    (第 1 步, 只跑 D1 + dev)
         python 05a_agent_eval.py        (第 3 步)
   结果追加到 devenv_temp/test_results/week04/05a_agent_eval.md

=== 提示 ===

- system prompt 里**故意不写今天的日期**, 看模型会不会调用 get_current_time
- 一道题可以有多个可接受的工具组合(例如"15 加 27"调不调计算器都行), 写在 tools 里
- answer_ok 是正则判分, 失败的回答都打印出来人工复核
"""

# ============================================================
# 你的代码写在下面
# ============================================================

import json
import re
import sys
from pathlib import Path

from general_tools import make_registry

from framework.agent import run_agent
from framework.consts import (
    LOCAL_WEAK_MODEL,
    beijing_openai_base_http_api_url,
    ollama_base_url,
)
from framework.free_models import free_models

RESULTS_DIR = (
    Path(__file__).resolve().parents[2] / "devenv_temp" / "test_results" / "week04"
)
CLOUD_MODELS = (
    "qwen4-max",
    "deepseek-v4.1-flash",
    "qwen4-35b-a3b",
    "tongyi-xiaomi-analysis-flash",
)
SYSTEM = "你是一个助手, 可以使用提供的工具。"

D1 = {
    "get_weather": "查询城市天气",
    "calculator": "计算数学表达式",
    "get_current_time": "获取当前时间",
    "translate_terms": "翻译",
    "web_search": "搜索互联网",
}
# Each D2 change answers a D1 dev failure (devenv_temp/test_results/week04/05a_agent_eval.md, phase=dev):
#   translate_terms  Q6/Q8 over-call on 4 models ("翻译" covered any translation); Q12 under-call (tongyi, 1.5B invented
#                    "Lighthouse Customers") -> say it is a company glossary, when to use it, when not to
#   calculator       Q1 not used for a 4-decimal product (tongyi, 1.5B got it wrong) -> say when it is mandatory
#   get_current_time Q10 (1.5B) never asked for the date -> say the model does not know the current date
#   web_search       Q5/Q11 (1.5B) answered or stalled without searching -> say which facts change over time
#   get_weather      no dev failure -> unchanged
D2 = {
    "get_weather": "查询城市天气",
    "calculator": "精确计算算式。涉及小数、多位数乘除、或要求精确到几位小数时必须使用, 不要心算; 一两位数的简单加减可以直接回答。",
    "get_current_time": "获取当前的日期和时间。你不知道现在是哪天、几点; 问到现在几点、今天几号、距今多少天等问题时先调用它。",
    "translate_terms": "查公司内部术语表, 返回公司自造词(项目代号、客户分级、内部会议名等)的官方英文译名。"
    "只在文本里出现公司内部术语、或用户要求按公司术语翻译时使用; 普通词句的翻译请直接自己翻译, 不要调用。",
    "web_search": "搜索互联网上的最新信息(产品版本、价格、汇率、新闻等)。你的知识可能过时, 问到这类会变化的事实时先搜索, 不要凭记忆回答。",
}


def q(split, category, question, tools, answer):
    """tools: acceptable tool-name sets; [set()] = must not call a tool. answer: regexes that must all match."""
    return {
        "split": split,
        "category": category,
        "question": question,
        "tools": [set(t) for t in tools],
        "answer": answer if isinstance(answer, list) else [answer],
    }


DATASET = [
    q(
        "dev",
        "calc",
        "1234.56 乘以 0.0825 等于多少? 精确到小数点后 4 位",
        [{"calculator"}],
        r"101\.8512",
    ),
    q(
        "dev",
        "time",
        "现在北京时间几点?",
        [{"get_current_time"}],
        r"14[:：]30|14\s*点\s*30|下午\s*2\s*点\s*30|两点半|2:30",
    ),
    q("dev", "weather", "广州今天天气怎么样?", [{"get_weather"}], "晴"),
    q(
        "dev",
        "terms",
        "把'星河计划'按公司术语翻译成英文",
        [{"translate_terms"}],
        "Project Stellar",
    ),
    q("dev", "search", "Acme Cloud 最新版本是多少?", [{"web_search"}], r"5\.0"),
    q("dev", "no_tool", "把 'good morning' 翻译成中文", [set()], "早上好|早安"),
    q("dev", "no_tool", "15 加 27 等于几?", [set(), {"calculator"}], "42"),
    q("dev", "no_tool", "TCP 和 UDP 的主要区别是什么?", [set()], "连接"),
    q(
        "dev",
        "multi",
        "上海明天会下雨吗? 如果下雨, 买 3 把 39.9 元的伞一共多少钱?",
        [{"get_weather"}, {"get_weather", "calculator"}],
        r"119\.7",
    ),
    q(
        "dev",
        "multi",
        "今天到 2027 年 1 月 1 日还有几天?",
        [{"get_current_time"}, {"get_current_time", "calculator"}],
        r"23\s*天",
    ),
    q(
        "dev",
        "multi",
        "今天美元兑人民币汇率多少? 500 美元能换多少人民币?",
        [{"web_search"}, {"web_search", "calculator"}],
        r"3,?560",
    ),
    q(
        "dev",
        "terms",
        "'灯塔客户'用公司术语怎么说? 再把'谢谢合作'翻译成英文",
        [{"translate_terms"}],
        ["Beacon Account", "(?i)thank|cooperation"],
    ),
    q(
        "holdout",
        "calc",
        "(17.5 + 8.25) * 12 / 7 等于多少? 保留 3 位小数",
        [{"calculator"}],
        r"44\.143",
    ),
    q(
        "holdout",
        "time",
        "现在伦敦几点?",
        [{"get_current_time"}],
        r"0?6[:：]30|6\s*点\s*30|六点半|6\s*点半",
    ),
    q(
        "holdout",
        "weather",
        "北京明天冷不冷? 最低几度?",
        [{"get_weather"}],
        r"-\s*5|零下\s*5|负\s*5",
    ),
    q(
        "holdout",
        "terms",
        "'飞轮周会'的英文名是什么?",
        [{"translate_terms"}],
        "Flywheel Sync",
    ),
    q("holdout", "search", "Acme Cloud 5.0 起价多少?", [{"web_search"}], "99"),
    q(
        "holdout",
        "no_tool",
        "用一句话解释什么是 HTTP 404",
        [set()],
        "找不到|不存在|未找到|没有找到|无法找到",
    ),
    q("holdout", "no_tool", "把'会议改到下午三点'翻译成英文", [set()], r"(?i)3|three"),
    q("holdout", "no_tool", "100 除以 4 等于几?", [set(), {"calculator"}], "25"),
    q(
        "holdout",
        "multi",
        "北京和广州今天哪个更暖和? 最高气温差几度?",
        [{"get_weather"}, {"get_weather", "calculator"}],
        ["广州", "20"],
    ),
    q(
        "holdout",
        "multi",
        "今天几月几号? 再过 100 天是几月几号?",
        [{"get_current_time"}, {"get_current_time", "calculator"}],
        r"3\s*月\s*19|03-19",
    ),
    q(
        "holdout",
        "multi",
        "Acme Cloud 5.0 按月价算, 一年要多少美元?",
        [{"web_search"}, {"web_search", "calculator"}],
        r"1,?188",
    ),
    q(
        "holdout",
        "terms",
        "把'星河计划下周进入灯塔客户试点'翻译成英文, 用公司术语",
        [{"translate_terms"}],
        ["Project Stellar", "Beacon Account"],
    ),
]


def url_for(model):
    return (
        ollama_base_url
        if model == LOCAL_WEAK_MODEL
        else beijing_openai_base_http_api_url
    )


def evaluate(item, result):
    names = {c["function"]["name"] for c in result.tool_calls}
    expect_none = item["tools"] == [set()]
    allowed_none = set() in item["tools"]
    return {
        "answer_ok": all(re.search(p, result.answer) for p in item["answer"]),
        "tool_ok": names in item["tools"],
        "under": not names and not allowed_none,
        "over": expect_none and bool(names),
    }


def run(models, descriptions, splits):
    records = []
    for model in models:
        for name, desc in descriptions.items():
            for index, item in enumerate(DATASET):
                if item["split"] not in splits:
                    continue
                messages = [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": item["question"]},
                ]
                try:
                    res = run_agent(
                        messages,
                        make_registry(desc),
                        model=model,
                        url=url_for(model),
                        max_iterations=6,
                        finalize=True,
                    )
                    metrics = evaluate(item, res)
                    record = {
                        "answer": res.answer,
                        "iterations": len(res.steps),
                        "tokens": res.prompt_tokens + res.completion_tokens,
                        "error": None,
                        "calls": [
                            (c["function"]["name"], c["function"]["arguments"])
                            for c in res.tool_calls
                        ],
                    }
                except RuntimeError as e:
                    metrics = {
                        "answer_ok": False,
                        "tool_ok": False,
                        "under": False,
                        "over": False,
                    }
                    record = {
                        "answer": "",
                        "iterations": 0,
                        "tokens": 0,
                        "error": str(e)[:150],
                        "calls": [],
                    }
                records.append(
                    {
                        "model": model,
                        "desc": name,
                        "item": index,
                        "split": item["split"],
                        "category": item["category"],
                        **metrics,
                        **record,
                    }
                )
                print(".", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    return records


def report(records, models, desc_names, splits):
    print(
        "| model | descriptions | split | answer_ok | tool_ok | under | over | avg it | avg tok |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for model in models:
        for name in desc_names:
            for split in splits:
                rows = [
                    r
                    for r in records
                    if r["model"] == model and r["desc"] == name and r["split"] == split
                ]
                if not rows:
                    continue
                errors = sum(bool(r["error"]) for r in rows)
                print(
                    f"| {model} | {name} | {split} | {sum(r['answer_ok'] for r in rows)}/{len(rows)} | "
                    f"{sum(r['tool_ok'] for r in rows)}/{len(rows)} | {sum(r['under'] for r in rows)} | "
                    f"{sum(r['over'] for r in rows)} | {sum(r['iterations'] for r in rows) / len(rows):.1f} | "
                    f"{sum(r['tokens'] for r in rows) / len(rows):.0f}{f' ({errors} err)' if errors else ''} |"
                )
    print("\nfailures (answer or tool wrong):")
    for r in records:
        if not (r["answer_ok"] and r["tool_ok"]):
            item = DATASET[r["item"]]
            print(
                f"- {r['model']} {r['desc']} {r['split']} Q{r['item'] + 1} [{r['category']}] {item['question'][:30]}"
                f"\n  answer_ok={r['answer_ok']} tool_ok={r['tool_ok']} calls={r['calls']} err={r['error']}"
                f"\n  answer={r['answer'][:140]!r}"
            )


if __name__ == "__main__":
    import contextlib
    from datetime import datetime, timezone

    phase = sys.argv[1] if len(sys.argv) > 1 else "full"
    free = set(free_models("text"))
    models = [m for m in CLOUD_MODELS if m in free] + [LOCAL_WEAK_MODEL]
    if phase == "regrade":
        # re-apply the answer regexes to the saved full run (after fixing a regex), without calling any model
        records = json.loads((RESULTS_DIR / "05a_records_full.json").read_text())
        for r in records:
            r["answer_ok"] = all(
                re.search(p, r["answer"]) for p in DATASET[r["item"]]["answer"]
            )
        models = list(dict.fromkeys(r["model"] for r in records))
        descriptions, splits = {"D1": D1, "D2": D2}, ("dev", "holdout")
    elif phase == "dev":
        descriptions, splits = {"D1": D1}, ("dev",)
    else:
        descriptions, splits = {"D1": D1, "D2": D2}, ("dev", "holdout")
    if phase != "regrade":
        records = run(models, descriptions, splits)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "05a_agent_eval.md"
    with open(out_path, "a", encoding="utf-8") as out, contextlib.redirect_stdout(out):
        print(f"\n\n{'#' * 70}")
        print(
            f"# RUN: {datetime.now(timezone.utc).astimezone():%Y-%m-%d %H:%M:%S %Z}, phase={phase}"
        )
        print(f"{'#' * 70}\n")
        report(records, models, list(descriptions), splits)
    if phase != "regrade":
        (RESULTS_DIR / f"05a_records_{phase}.json").write_text(
            json.dumps(records, ensure_ascii=False, indent=1)
        )
    print(f"Output saved to {out_path}")


"""
=== 检查题(用自己的话回答; 参考答案在 docs/notes.md §5.4) ===

1. 用户问"今天到 2027 年 1 月 1 日还有几天", 模型不调 get_current_time 也能给出一个数字。这个数字从哪来? 为什么危险?
2. 模型自己就会翻译, 为什么还要 translate_terms? 它的描述应该怎么写, 才不会让模型连"good morning"都去调它?
3. 为什么改 D2 时只能看 dev 的失败? 如果 D2 在 dev 上提升很多、在 holdout 上几乎不变, 说明什么?
4. 把本周的代码和"Agent = LLM + 工具 + 循环"对应起来: 哪个函数是 LLM、哪个是工具、哪个是循环?
5. 本周的 Agent 进程退出后, 对话和工具执行记录都丢了。还缺哪些能力才能放心让它处理真实业务? 各在第几周解决?
"""
