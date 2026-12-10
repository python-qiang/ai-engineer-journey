"""
第2周 - 第4节 - 任务4: Prompt Cache(提示缓存)友好排版

=== 本任务完成后你需要掌握的 ===

1. Prompt cache 是什么(概念层面, 不深入 Transformer):
   - 模型处理输入时要先算一遍整段 prompt(prefill, 预填充), prompt 越长越慢、越贵
   - 如果这次请求的**开头一段**和最近某次请求**一模一样**, 服务端可以复用上次算好的中间结果
     (KV cache, 键值缓存), 这段就不用重算 —— 这就是 prefix caching(前缀缓存)
   - 关键词是"前缀": 只有从第一个 token 开始连续相同的部分能复用, 中间改一个字, 后面全部作废
   - 观测方式: usage.prompt_tokens_details.cached_tokens(这次输入里有多少 token 命中缓存)

2. 缓存友好的排版原则(本任务用实验验证):
   - 静态内容在前(system 规则、长文档、few-shot 示例), 动态内容在后(用户问题、当前时间、用户名)
   - 把"当前时间""用户名""请求 ID"这类每次都变的东西放进 system 开头, 是最常见的缓存杀手
   - few-shot 示例的顺序固定下来; 每次随机打乱示例 = 每次都换了前缀

3. 缓存的现实约束:
   - 有最小长度门槛, 而且按块(block)命中, cached_tokens 往往是某个整数的倍数, 不是逐 token 精确匹配
   - 隐式缓存(implicit cache, 服务端自动做)是 best-effort(尽力而为): 不保证命中,
     第二次请求可能落到另一台机器上而没命中; 不能把"一定命中"写进成本预算
   - 收益: 命中部分按更低的单价计费(具体折扣以厂商定价页为准, 本项目只用免费额度, 不核算金额),
     prefill 变短理论上 TTFT(首字延迟)更低, 但网络抖动可能盖过这个差别 —— 用数据说话

=== 本任务不需要关心的 ===

- KV cache 的数学原理(attention 里的 K/V 矩阵) -> 了解"中间结果可复用"即可
- 显式缓存(explicit cache: 在请求里手动标记哪段要缓存, 如 Anthropic 的 cache_control):
  各家接口不同, 本实验只测服务端自动的隐式缓存
- 本地推理框架(vLLM、Ollama)的 prefix cache 配置 -> 部署相关, 不是本周内容
- 缓存的具体折扣金额 -> 看厂商定价页, 不要凭记忆

=== 练习 ===

长静态前缀: 一份虚构公司的商品知识库(约 300 个 SKU, 每行价格 / 保修 / 可退天数), 放在 system 里,
后面跟 2 条 few-shot 示例, 最后才是用户问题。每个实验在知识库开头放一个新的随机"版本号",
保证实验之间互不借用缓存(这个版本号放在开头, 本身就是"动态内容放前面会让缓存失效"的例子)。

E1 预热: 前缀不变, 连续问 6 个不同问题 -> cached_tokens 从 0 变成命中了吗? 第几次开始命中? 每次都命中吗?
E2 排版对比: 每次请求都带"当前时间 + 用户名"
   - bad: 动态信息放在 system 最前面
   - good: 动态信息放进最后一条 user 消息
   比较两种排版的命中率和 TTFT(bad 每次都是冷启动, 正好当 TTFT 的对照组)
E3 改一个字: 预热后, 分别在知识库 10% / 50% / 90% 的位置改一个数字, 再交换两条 few-shot 的顺序,
   看 cached_tokens 占 prompt 的比例是否大致等于"改动点之前的长度占比"
E4 门槛和粒度: 知识库只放 2 / 12 / 30 / 65 个 SKU(前缀从几百到几千 token), 每种连发两次,
   看第二次是否命中、命中数是多少的倍数

产出: 每个实验一张表; 写结论:
   - 缓存从第几次开始命中, 命中稳定吗?
   - 动态信息放错位置, 损失多少 cached_tokens? TTFT 有没有可测的差别?
   - "改一个字"的位置和 cached_tokens 的关系, 能不能说明"按前缀匹配"?
   - 最小门槛和块大小大约是多少? (只对本次测的模型成立)

   运行: python 04d_prompt_cache_layout.py [--model X]
   结果追加到 devenv_temp/test_results/week02/04d_prompt_cache_layout.md, 原始记录另存 JSON

=== 实际完成情况(2026-12-09) ===

- qwen4-35b-a3b、deepseek-v4.1-flash 各跑 1 轮, 结果见 notes §15
- 第 2 次起稳定命中约 98% 的输入; 动态信息放在 system 开头则一次都不命中
- 改一个字后命中比例 ≈ 改动点之前的占比(10%→9-10%, 50%→48-50%, 90%→89%)
- 块大小: qwen 256、deepseek 128; 1 万 token 输入上 TTFT 冷热差别测不出来

=== 提示 ===

- stream_chat 新增了 timing 参数: 传一个空 dict, 调用后 timing["ttft"] 就是首字延迟
- cached_tokens 在 usage["prompt_tokens_details"]["cached_tokens"]; 字段缺失记 None, 不要记 0
- 问题都是"SKU-xxx 的保修是几个月"这类有标准答案的题, 顺便用 framework/judging.py 判对错,
  确认模型确实读了知识库(缓存不应该改变答案)
- TTFT 用中位数(median)比较, 不用平均数: 单次网络抖动会把平均数拉偏
"""

# ============================================================
# 你的代码写在下面
# ============================================================

import json
import secrets
import statistics
import time
from pathlib import Path

import httpx

from framework.chat import stream_chat
from framework.free_models import free_models
from framework.judging import judge

N_PRODUCTS = 300
CATEGORIES = (
    "蓝牙耳机",
    "保温杯",
    "机械键盘",
    "台灯",
    "电动牙刷",
    "充电宝",
    "运动水壶",
    "无线鼠标",
    "空气炸锅",
    "加湿器",
)
CITIES = ("深圳", "宁波", "苏州", "东莞", "杭州", "厦门")
WARRANTY_MONTHS = (6, 12, 18, 24, 36)
RETURN_DAYS = (7, 15, 30)

POLICY_HEADER = """一、退换货总则
1. 商品签收后, 在该商品"可退天数"内可申请无理由退货, 需保留完整包装、配件和发票。
2. 质量问题在保修期内免费维修或更换, 往返运费由公司承担; 非质量问题退货, 运费由顾客承担。
3. 定制类商品、已拆封的个人护理类商品(如电动牙刷刷头)不支持无理由退货。
二、保修说明
1. 保修期从签收之日起计算, 以下表"保修"一列为准。
2. 人为损坏、进水、私自拆机不在保修范围内。
三、商品清单(SKU | 名称 | 价格 | 保修 | 可退天数 | 产地)"""

SYSTEM_RULES = "你是商品客服助手, 只根据知识库回答。问题要求只答数字时, 只输出数字本身, 不要单位和解释。"

FEW_SHOT = [(5, "price"), (10, "return")]

QUESTIONS = [
    (17, "warranty"),
    (88, "return"),
    (143, "price"),
    (202, "warranty"),
    (256, "return"),
    (299, "price"),
]
FIELD_QUESTION = {
    "warranty": "SKU-{sku:03d} 的保修是几个月? 只答数字",
    "return": "SKU-{sku:03d} 签收后几天内可退? 只答数字",
    "price": "SKU-{sku:03d} 的价格是多少元? 只答数字",
}
USERS = ("小明", "Alice", "小红", "Bob", "小刚", "Carol")


def product(i):
    return {
        "sku": i,
        "name": f"{CATEGORIES[i % len(CATEGORIES)]} {chr(65 + i % 26)}{i % 9 + 1}",
        "price": 49 + (i * 37) % 950,
        "warranty": WARRANTY_MONTHS[(i * 7) % len(WARRANTY_MONTHS)],
        "return": RETURN_DAYS[(i // 3) % len(RETURN_DAYS)],
        "city": CITIES[(i * 5) % len(CITIES)],
    }


def catalog_lines(n):
    lines = []
    for i in range(1, n + 1):
        p = product(i)
        lines.append(
            f"SKU-{i:03d} | {p['name']} | {p['price']} 元 | 保修 {p['warranty']} 个月 | "
            f"可退 {p['return']} 天 | {p['city']}"
        )
    return lines


def build_doc(version, n=N_PRODUCTS, edit_at=None):
    """Knowledge base text. edit_at (0-1) changes one digit at that relative position."""
    body = POLICY_HEADER + "\n" + "\n".join(catalog_lines(n))
    if edit_at is not None:
        pos = int(len(body) * edit_at)
        while not body[pos].isdigit():
            pos += 1
        body = body[:pos] + str((int(body[pos]) + 1) % 10) + body[pos + 1 :]
    return f"知识库版本: {version}\n{body}"


def few_shot_turns(swap=False):
    turns = []
    examples = list(reversed(FEW_SHOT)) if swap else FEW_SHOT
    for sku, field in examples:
        turns.append({"role": "user", "content": FIELD_QUESTION[field].format(sku=sku)})
        turns.append({"role": "assistant", "content": str(product(sku)[field])})
    return turns


def build_messages(doc, question, dynamic=None, dynamic_first=False, swap=False):
    system = f"{SYSTEM_RULES}\n\n{doc}"
    user = question
    if dynamic and dynamic_first:
        system = f"{dynamic}\n{system}"
    elif dynamic:
        user = f"{dynamic}\n{question}"
    return [
        {"role": "system", "content": system},
        *few_shot_turns(swap),
        {"role": "user", "content": user},
    ]


def ask(messages, model, gt=None):
    """One call -> one record; API errors are recorded, not raised."""
    record = {
        "model": model,
        "content": None,
        "prompt_tokens": None,
        "cached_tokens": None,
        "ttft": None,
        "error": None,
        "gt": gt,
        "correct": None,
    }
    timing = {}
    start = time.time()
    try:
        content, usage, _ = stream_chat(
            messages, model=model, print_content=False, timing=timing
        )
        record["content"] = content
        if usage:
            record["prompt_tokens"] = usage.get("prompt_tokens")
            record["cached_tokens"] = (usage.get("prompt_tokens_details") or {}).get(
                "cached_tokens"
            )
        if gt is not None:
            record["correct"] = judge(content, gt)
    except (RuntimeError, httpx.HTTPError) as e:
        record["error"] = f"{type(e).__name__}: {str(e)[:200]}"
    record["latency"] = time.time() - start
    record["ttft"] = timing.get("ttft")
    return record


def question_and_gt(index):
    sku, field = QUESTIONS[index % len(QUESTIONS)]
    return FIELD_QUESTION[field].format(sku=sku), str(product(sku)[field])


def new_version():
    return secrets.token_hex(4)


def _fmt(value, digits=2):
    if value is None:
        return "-"
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def _ratio(record):
    if record["cached_tokens"] is None or not record["prompt_tokens"]:
        return "-"
    return f"{record['cached_tokens'] / record['prompt_tokens']:.0%}"


def print_records(title, rows):
    print(f"\n### {title}")
    print(
        "| # | label | prompt_tokens | cached_tokens | cached % | ttft(s) | latency(s) | correct |"
    )
    print(
        "|---|-------|---------------|---------------|----------|---------|------------|---------|"
    )
    for i, (label, r) in enumerate(rows, 1):
        if r["error"]:
            print(f"| {i} | {label} | error: {r['error'][:60]} |||||| ")
            continue
        print(
            f"| {i} | {label} | {r['prompt_tokens']} | {_fmt(r['cached_tokens'])} | {_ratio(r)} | "
            f"{_fmt(r['ttft'])} | {r['latency']:.2f} | {r['correct']} |"
        )


def median_ttft(records):
    values = [r["ttft"] for r in records if r["ttft"] is not None]
    return statistics.median(values) if values else None


def e1_warmup(model):
    doc = build_doc(new_version())
    rows = []
    for i in range(6):
        question, gt = question_and_gt(i)
        rows.append((f"Q{i + 1}", ask(build_messages(doc, question), model, gt)))
    print_records("E1 warm-up: same prefix, 6 different questions", rows)
    return rows


def e2_layout(model):
    results = {}
    for layout, dynamic_first in (
        ("bad (dynamic first)", True),
        ("good (dynamic last)", False),
    ):
        doc = build_doc(new_version())
        rows = []
        for i in range(6):
            question, gt = question_and_gt(i)
            dynamic = f"当前时间: 2026-12-09 10:{i:02d}:{(i * 17) % 60:02d}; 当前用户: {USERS[i]}"
            messages = build_messages(
                doc, question, dynamic=dynamic, dynamic_first=dynamic_first
            )
            rows.append((f"{layout} #{i + 1}", ask(messages, model, gt)))
        print_records(f"E2 layout: {layout}", rows)
        results[layout] = rows

    print("\n### E2 summary (calls 2-6, the first call is cold in both layouts)")
    print("| layout | hits (cached>0) | total cached_tokens | median ttft(s) |")
    print("|--------|-----------------|---------------------|----------------|")
    for layout, rows in results.items():
        later = [r for _, r in rows[1:] if not r["error"]]
        hits = sum(bool(r["cached_tokens"]) for r in later)
        cached = sum(r["cached_tokens"] or 0 for r in later)
        print(
            f"| {layout} | {hits}/{len(later)} | {cached} | {_fmt(median_ttft(later))} |"
        )
    return results


def e3_edit_position(model):
    version = new_version()
    question, gt = question_and_gt(0)
    rows = []
    # Two warm-up calls: implicit caching is best-effort, a single call may not leave a cache entry.
    for i in range(2):
        rows.append(
            (
                f"warm-up {i + 1}",
                ask(build_messages(build_doc(version), question), model, gt),
            )
        )
    for edit_at in (0.1, 0.5, 0.9):
        messages = build_messages(build_doc(version, edit_at=edit_at), question)
        rows.append((f"edit at {edit_at:.0%} of doc", ask(messages, model)))
    rows.append(
        (
            "swap few-shot order",
            ask(build_messages(build_doc(version), question, swap=True), model, gt),
        )
    )
    print_records(
        "E3 change one character (cached % should track the edit position)", rows
    )
    return rows


def e4_threshold(model):
    rows = []
    for n in (2, 12, 30, 65):
        doc = build_doc(new_version(), n=n)
        question, gt = FIELD_QUESTION["price"].format(sku=1), str(product(1)["price"])
        for attempt in (1, 2):
            rows.append(
                (
                    f"{n} SKUs, call {attempt}",
                    ask(build_messages(doc, question), model, gt),
                )
            )
    print_records("E4 minimum length and block size (look at call 2)", rows)
    return rows


RESULTS_DIR = (
    Path(__file__).resolve().parents[2] / "devenv_temp" / "test_results" / "week02"
)
DEFAULT_MODELS = ("qwen4-35b-a3b", "deepseek-v4.1-flash")


def _plain(rows):
    return [{"label": label, **record} for label, record in rows]


def run(models):
    free = set(free_models("text"))
    for model in models:
        if model not in free:
            print(f"\n## model={model}: skipped, not in the free-quota list")
            continue
        print(f"\n## model={model}")
        e1 = e1_warmup(model)
        e2 = e2_layout(model)
        data = {
            "model": model,
            "e1": _plain(e1),
            "e2": {layout: _plain(rows) for layout, rows in e2.items()},
            "e3": _plain(e3_edit_position(model)),
            "e4": _plain(e4_threshold(model)),
        }
        (RESULTS_DIR / f"04d_records_{model}.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8"
        )


if __name__ == "__main__":
    import argparse
    import contextlib
    from datetime import datetime, timezone

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", action="append", help="free text model to test (repeatable)"
    )
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "04d_prompt_cache_layout.md"
    with open(out_path, "a", encoding="utf-8") as out, contextlib.redirect_stdout(out):
        print(f"\n\n{'#' * 70}")
        print(f"# RUN: {datetime.now(timezone.utc).astimezone():%Y-%m-%d %H:%M:%S %Z}")
        print(f"{'#' * 70}")
        run(args.model or DEFAULT_MODELS)

    print(f"Output saved to {out_path}")


"""
=== 检查题(用自己的话回答; 参考答案在 docs/notes.md §15.5) ===

1. 每个实验都在知识库开头放一个随机版本号。为什么这能保证实验之间互不借用缓存?
2. E3 里改动点在 10% / 50% / 90% 时命中比例分别约 9% / 48% / 89%。这说明缓存是怎么匹配的? 如果是按内容片段匹配, 结果会是什么样?
3. E3 交换 few-shot 顺序后命中没有变化。能据此得出"few-shot 顺序不影响缓存"吗? 为什么?
4. 缓存命中了 98% 的输入, 为什么 TTFT 中位数几乎没变? 想测出 TTFT 收益, 实验该怎么改?
5. 业务要求每次请求都告诉模型"当前时间和当前用户", 这段信息该放在哪里? 有什么需要验证的代价?
"""
