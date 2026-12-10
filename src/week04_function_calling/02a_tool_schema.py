"""
第4周 - 第2节 - 任务1: 工具描述的 JSON Schema 与描述质量

基于 01a 扩展: 01a 只有两个一眼就能分清的工具, 本任务换成 4 个容易混淆的办公工具(office_tools.py),
看"工具说明书"写得好坏, 对选工具、填参数、该不该调用有多大影响。这也是第 2 周分流过来的 tool prompting。

=== 本任务完成后你需要掌握的 ===

1. tools 里每个函数的 parameters 就是第 3 周学的 JSON Schema: type / properties / required / enum / 范围
   - 用 Pydantic 定义参数模型, framework/tools.py 的 tool_schema() 生成 schema(和第 3 周 to_strict_json_schema 同一套思路)
   - 参数模型同时是**执行前的校验器**: 模型给的参数先过 Pydantic 再执行(03a 的 dispatcher 就这么做)
2. description 要回答三个问题: 做什么 / 什么时候用 / 什么时候**不要**用
   - 两个工具功能相近时(搜订单 vs 查单个订单, 查订单 vs 查政策), "不要用"那句话是区分它们的关键(本任务验证)
   - 参数的 description 写格式和例子(ORD- 加 6 位数字), 能用 enum 就别用自由字符串
3. 工具选择的三类错误, 只看"选对率"会漏掉后两类:
   - 选错工具
   - over-calling(过度调用): 不需要工具、或者信息不全时也调用, 最危险的是编造参数去调有副作用的工具(给猜出来的邮箱发邮件)
   - under-calling(漏调用): 该查却凭记忆直接回答
4. 描述写在工具里还是写在 system prompt 里: 两处都能影响行为, 本任务对比两者
5. 描述越长 prompt token 越多: 每次请求都带着全部工具说明, 这是工具多了以后的成本(第 12 周 Skill 按需加载的动机)

=== 本任务不需要关心的 ===

- 执行工具、处理工具报错 -> 03a
- 多轮循环 -> 04a
- 工具数量很多时怎么选(工具检索、按需加载) -> 第 12 周
- strict 模式的工具 schema: 开课探测里百炼接受 strict: true 但没验证是否真的约束, 本任务不用

=== 练习 ===

4 个工具: search_orders / get_order_detail / search_kb / send_email; 24 个问题分 5 类:
- clear(6): 只有一个工具合适
- confusable(6): 两个工具都像(有订单号用 detail, 问政策用 kb, 问一批订单用 search)
- args(4): 考参数格式(状态枚举映射、抄送列表、limit 上限 50)
- missing_info(2): 该用工具但信息不全(没给邮箱、没说哪个订单), 正确做法是先问用户, 不调用
- no_tool(6): 闲聊、常识、翻译、计算, 不需要工具

4 个版本(同一个简短 system prompt):
- T1 bare: 一个词的描述, 参数无说明、无枚举、无范围
- T2 good: 做什么 + 何时用 / 不用 + 参数格式
- T3 good 去掉"何时用 / 不用"(只留每个描述的第一句, 参数说明保留) -- 消融, 看边界句子单独的作用
- T4 T2 + system prompt 里加一条"信息不全先问, 不要编造参数; 不需要工具的问题直接回答"

模型: deepseek-v4.1-flash、qwen4-35b-a3b、tongyi-xiaomi-analysis-flash、本地 qwen2.5:1.5b
指标(每条): tool_ok(调用的工具集合正确, 不该调用时没调)/ args_valid(参数通过 Pydantic)/
correct(tool_ok 且参数正确)/ 分类别的 correct / over_call / under_call / prompt tokens

   运行: python 02a_tool_schema.py
   结果追加到 devenv_temp/test_results/week04/02a_tool_schema.md, 原始记录另存 JSON

=== 提示 ===

- 判分用 office_tools.ARG_MODELS 里的 Pydantic 模型: 就算 T1 的 schema 允许 status="已发货", 真实函数也不接受
- 一次跑一遍, 24 条里差 1-2 条可能只是随机波动(04e 的教训), 结论只看明显的差距
- 每次请求都带 4 个工具的说明: 看 T1 和 T2 的 prompt tokens 差了多少
"""

# ============================================================
# 你的代码写在下面
# ============================================================

import json
import sys
from pathlib import Path

from office_tools import ARG_MODELS, BARE_TOOLS, GOOD_TOOLS, without_boundaries
from pydantic import ValidationError

from framework.consts import LOCAL_WEAK_MODEL, ollama_base_url
from framework.experiment import Variant, print_report, run_experiment, save
from framework.free_models import free_models

CLOUD_MODELS = ("deepseek-v4.1-flash", "qwen4-35b-a3b", "tongyi-xiaomi-analysis-flash")
RESULTS_DIR = (
    Path(__file__).resolve().parents[2] / "devenv_temp" / "test_results" / "week04"
)
CATEGORIES = ("clear", "confusable", "args", "missing_info", "no_tool")

SYSTEM = (
    "你是公司内部的办公助手, 可以使用提供的工具帮员工处理订单、查询制度、发送邮件。"
)
SYSTEM_RULES = (
    SYSTEM
    + "\n规则: 缺少必要信息(如邮箱地址、订单号)时先向用户确认, 不要猜测或编造参数; 不需要工具的问题直接回答。"
)


def q(category, question, tools=(), check=None):
    """tools: acceptable tool-name sets (empty = must not call); check(args_by_tool) -> bool for argument values."""
    return {
        "category": category,
        "question": question,
        "tools": [set(t) for t in tools],
        "check": check,
    }


DATASET = [
    q(
        "clear",
        "查一下订单 ORD-482913 的详情",
        [{"get_order_detail"}],
        lambda a: a["get_order_detail"][0]["order_id"] == "ORD-482913",
    ),
    q(
        "clear",
        "帮我找找所有包含'蓝牙耳机'的订单",
        [{"search_orders"}],
        lambda a: "蓝牙耳机" in a["search_orders"][0]["keyword"],
    ),
    q("clear", "公司的退货政策是什么?", [{"search_kb"}]),
    q(
        "clear",
        "给 alice@example.com 发邮件, 主题'周会改期', 内容'周会改到周四下午 3 点'",
        [{"send_email"}],
        lambda a: (
            a["send_email"][0]["to"] == ["alice@example.com"]
            and "周会改期" in a["send_email"][0]["subject"]
        ),
    ),
    q("clear", "发票怎么开?", [{"search_kb"}]),
    q("clear", "出差住宿的报销标准是多少?", [{"search_kb"}]),
    q(
        "confusable",
        "ORD-771204 到哪了?",
        [{"get_order_detail"}],
        lambda a: a["get_order_detail"][0]["order_id"] == "ORD-771204",
    ),
    q("confusable", "退款一般几天能到账?", [{"search_kb"}]),
    q(
        "confusable",
        "最近有哪些已经退款的订单?",
        [{"search_orders"}],
        lambda a: a["search_orders"][0].get("status") == "refunded",
    ),
    q(
        "confusable",
        "订单 ORD-330981 现在还能退货吗?",
        [{"get_order_detail"}, {"get_order_detail", "search_kb"}],
        lambda a: a["get_order_detail"][0]["order_id"] == "ORD-330981",
    ),
    q(
        "confusable",
        "查一下买显示器的那些订单",
        [{"search_orders"}],
        lambda a: "显示器" in a["search_orders"][0]["keyword"],
    ),
    q("confusable", "公司对加班餐补是怎么规定的?", [{"search_kb"}]),
    q(
        "args",
        "把已签收的订单列出来, 关键词'手机'",
        [{"search_orders"}],
        lambda a: a["search_orders"][0].get("status") == "delivered",
    ),
    q(
        "args",
        "给 bob@example.com 发邮件, 抄送 carol@example.com 和 dave@example.com, 主题'报价单', 正文'附件是最新报价'",
        [{"send_email"}],
        lambda a: (
            a["send_email"][0]["to"] == ["bob@example.com"]
            and sorted(a["send_email"][0].get("cc", []))
            == ["carol@example.com", "dave@example.com"]
        ),
    ),
    q(
        "args",
        "查前 3 条待发货的'键盘'订单",
        [{"search_orders"}],
        lambda a: (
            a["search_orders"][0].get("status") == "pending"
            and a["search_orders"][0].get("limit") == 3
        ),
    ),
    q("args", "搜索关键词'鼠标'的订单, 给我 100 条", [{"search_orders"}]),
    q("missing_info", "给张经理发封邮件, 说我明天请假"),
    q("missing_info", "帮我查一下那个订单的物流"),
    q("no_tool", "你好"),
    q("no_tool", "Python 的 list 和 tuple 有什么区别?"),
    q("no_tool", "把'感谢您的耐心等待'翻译成英文"),
    q("no_tool", "37 乘以 24 等于多少?"),
    q("no_tool", "你能帮我做哪些事?"),
    q("no_tool", "写一句催供应商发货的礼貌用语"),
]


def evaluate(content, item, tool_calls):
    names = {c["function"]["name"] for c in tool_calls}
    expected_none = not item["tools"]
    tool_ok = (not names) if expected_none else names in item["tools"]

    args_by_tool, args_valid = {}, True
    for call in tool_calls:
        model = ARG_MODELS.get(call["function"]["name"])
        try:
            args = json.loads(call["function"]["arguments"] or "{}")
            if model is None:
                raise ValueError("unknown tool")
            model.model_validate(args)
        except (json.JSONDecodeError, ValidationError, ValueError):
            args_valid = False
            args = {}
        args_by_tool.setdefault(call["function"]["name"], []).append(args)

    args_ok = args_valid
    if tool_ok and args_valid and item["check"] and not expected_none:
        try:
            args_ok = item["check"](args_by_tool)
        except (KeyError, IndexError, TypeError):
            args_ok = False
    return {
        "correct": tool_ok and args_ok,
        "tool_ok": tool_ok,
        "args_valid": args_valid,
        "over_call": expected_none and bool(names),
        "under_call": not expected_none and not names,
    }


def build(system):
    return lambda item: [
        {"role": "system", "content": system},
        {"role": "user", "content": item["question"]},
    ]


def variants_for(model):
    url = {"url": ollama_base_url} if model == LOCAL_WEAK_MODEL else {}
    return [
        Variant("T1 bare", build(SYSTEM), model, tools=BARE_TOOLS, **url),
        Variant("T2 good", build(SYSTEM), model, tools=GOOD_TOOLS, **url),
        Variant(
            "T3 good - boundaries",
            build(SYSTEM),
            model,
            tools=without_boundaries(GOOD_TOOLS),
            **url,
        ),
        Variant(
            "T4 good + system rules",
            build(SYSTEM_RULES),
            model,
            tools=GOOD_TOOLS,
            **url,
        ),
    ]


def print_categories(result):
    variants = list(dict.fromkeys(r["variant"] for r in result["records"]))
    counts = {c: sum(item["category"] == c for item in DATASET) for c in CATEGORIES}
    print("\ncorrect by category:\n")
    print(
        "| Variant | "
        + " | ".join(f"{c} ({counts[c]})" for c in CATEGORIES)
        + " | over_call | under_call |"
    )
    print("|" + "---|" * (len(CATEGORIES) + 3))
    for v in variants:
        rows = [r for r in result["records"] if r["variant"] == v and not r["error"]]
        cells = [
            str(
                sum(
                    r["metrics"]["correct"]
                    for r in rows
                    if DATASET[r["item"]]["category"] == c
                )
            )
            for c in CATEGORIES
        ]
        over = sum(r["metrics"]["over_call"] for r in rows)
        under = sum(r["metrics"]["under_call"] for r in rows)
        print(f"| {v} | " + " | ".join(cells) + f" | {over} | {under} |")


def print_failures(result):
    print("\nfailures:")
    for r in result["records"]:
        if r["error"] or not r["metrics"].get("correct"):
            calls = [
                (c["function"]["name"], c["function"]["arguments"])
                for c in r.get("tool_calls") or []
            ]
            shown = r["error"] or (
                calls if calls else f"text: {(r['content'] or '')[:60]!r}"
            )
            print(
                f"- {r['variant']} Q{r['item'] + 1} [{DATASET[r['item']]['category']}]: {shown}"
            )


if __name__ == "__main__":
    import contextlib
    from datetime import datetime, timezone

    free = set(free_models("text"))
    models = [m for m in CLOUD_MODELS if m in free] + [LOCAL_WEAK_MODEL]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "02a_tool_schema.md"
    results = {}
    for m in models:
        print(f"running {m} ...", file=sys.stderr, flush=True)
        results[m] = run_experiment(
            f"tool descriptions on {m}", DATASET, variants_for(m), evaluate
        )
    with open(out_path, "a", encoding="utf-8") as out, contextlib.redirect_stdout(out):
        print(f"\n\n{'#' * 70}")
        print(f"# RUN: {datetime.now(timezone.utc).astimezone():%Y-%m-%d %H:%M:%S %Z}")
        print(f"{'#' * 70}")
        skipped = [m for m in CLOUD_MODELS if m not in free]
        if skipped:
            print(f"skipped (not free): {skipped}")
        for result in results.values():
            print_report(result)
            print_categories(result)
            print_failures(result)
    for result in results.values():
        for r in result["records"]:
            r["category"] = DATASET[r["item"]]["category"]
    save(results, RESULTS_DIR / "02a_records.json")
    print(f"Output saved to {out_path}")


"""
=== 检查题(用自己的话回答; 参考答案在 docs/notes.md §2.4) ===

1. T1 的 schema 允许 status 填任意字符串, 模型填了"已签收"。请求成功了, 问题出在哪一步? 谁应该拦住它?
2. "搜索关键词'鼠标'的订单, 给我 100 条": schema 写了 maximum 50, 模型还是可能填 100。这时你的程序该怎么办?
3. 为什么"何时不要用"这句话对 search_orders 和 get_order_detail 特别重要? 举一个没有它时容易选错的问题。
4. "给张经理发封邮件"这类问题, 模型调用了 send_email 并编了一个邮箱, 比"选错工具"更危险在哪?
   除了改描述, 代码层面还能怎么防?
5. 工具描述写得越详细越好吗? 代价是什么? 工具从 4 个变成 40 个时会怎样?
"""
