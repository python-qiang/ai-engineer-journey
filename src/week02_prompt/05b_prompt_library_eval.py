"""
第2周 - 第5节 - 任务2: Prompt 库、版本管理与 Micro-Eval(微型评估)

基于 05a 和 04e 扩展: 把前面各周写过的 prompt 收进 src/prompts/ 模板库, 用快照测试锁住它们,
再用 04e 的 runner 对 intent 模板的 v1 / v2 做一次"改 prompt 先跑分"的对比。

=== 本任务完成后你需要掌握的 ===

1. Prompt as Code(像代码一样管理 prompt)的五件套:
   - 模板(template): 文本和变量分开(05a)
   - 变量(variables): 写在模板开头的注释里, 渲染时漏传就报错
   - 版本(version): 同时要跑 A/B 的版本用文件名区分(intent.v1.j2 / intent.v2.j2);
     单个版本的修改历史交给 Git —— 两者不冲突
   - 测试用例(test cases): 固定的输入 + 标准答案, 改 prompt 之后跑一遍(本任务的 Micro-Eval)
   - 快照(snapshot): 固定输入渲染出的完整 messages 存成文件, 模板一改, 测试就会显示出 diff,
     逼你确认"这个改动是故意的"

2. 移植旧 prompt 时先证明"没改坏": parity test(一致性测试)
   - 把 01a / 03b / 04b / 04c / 第 8 周的 prompt 改成模板后, 用同样的输入分别渲染模板和调用原来的代码,
     结果必须逐字相同。先保证等价, 再谈优化

3. "无评测不修改"和它的陷阱:
   - v2 的标签定义是看过 04a 的 12 条测试题之后写的, 在这 12 条上变好, 只能说明"修好了已知的错",
     不能说明"泛化(generalization, 在没见过的数据上也好)"
   - 所以另造 8 条 holdout(留出集: 写 prompt 时没看过的题), 两个集合分开报告
   - 这和 04a 的"示例池与测试集分开"、04b 的 holdout 是同一个道理

=== 本任务不需要关心的 ===

- prompt 管理平台、线上 A/B 流量实验 -> 第 14 周
- 自动化回归进 CI(持续集成) -> 第 16 周; 现在手动跑测试文件
- DSPy 这类自动优化 prompt 的工具 -> 第 9 周以后
- 原文件(01a / 03b / 04b / 04c / rag.py)改成从模板库读 prompt -> 不改; 它们是当时的学习记录,
  parity test 已经保证模板和它们一致, 以后的新代码直接用模板库

=== 练习 ===

1. 模板库(src/prompts/, 共 7 个模板):
   classification/intent.v1 / v2(05a)、review/code_reviewer.v1(01a)、chat/summary_compaction.v1(03b)、
   routing/reasoning_risk.v1(04b)、extraction/review_sentiment.v1(04c C4)、rag/grounded_answer.v1(第 8 周)
2. tests/05b_test_prompt_library.py: 4 个 parity + 7 个 snapshot; 加 --update 刷新快照
3. Micro-Eval: intent v1 / v2 / v2 + 6 条 few-shot, 在 04a 的 12 条测试题、8 条简单 holdout、
   8 条边界题 holdout 上各跑 2 轮
4. 写结论: v2 在测试题和 holdout 上的提升一样大吗? few-shot 还有额外收益吗?

   运行: python 05b_prompt_library_eval.py
   结果追加到 devenv_temp/test_results/week02/05b_prompt_library_eval.md, 原始记录另存 JSON

=== 实际完成情况(2026-12-09) ===

- 7 个模板, 4 个 parity + 7 个 snapshot 全部通过; 结果见 notes §18
- 测试题上 v1 9/12 -> v2 约 11 -> v2+few-shot 约 12; 第一份 holdout 太简单(三个版本都 8/8), 测不出泛化,
  于是加了一份边界题 holdout: v1 7 -> v2 7.5 -> v2+few-shot 8, 提升比测试题上小

=== 提示 ===

- 判分沿用 04a 的 parse_label: 回答里恰好出现一个合法标签才取它, 否则算无效
- 模型用免费的 deepseek-v4.1-flash, thinking 关(意图分类不需要推理, 见 04b)
- 快照文件要提交进 Git, 它们本身就是"这个版本的 prompt 长什么样"的记录
"""

# ============================================================
# 你的代码写在下面
# ============================================================

from pathlib import Path

from common.intent_data import DATASET, EXAMPLES, LABEL_DEFINITIONS, LABELS, parse_label

from framework.experiment import Variant, print_report, run_experiment, save
from framework.free_models import free_models
from framework.prompts import render_messages

MODEL = "deepseek-v4.1-flash"
INTENT = "classification/intent"

HOLDOUT = [
    {"text": "我昨天下的单，今天能发出吗，急用", "gt": "催单"},
    {"text": "快递显示已到驿站，但我查不到取件码", "gt": "物流查询"},
    {"text": "这个充电宝能带上飞机吗，容量多大", "gt": "商品咨询"},
    {"text": "买错型号了，还没拆封，能退吗", "gt": "退换货"},
    {"text": "你们这服务太差了，电话打了三次都没人接", "gt": "投诉"},
    {"text": "店铺周年庆什么时候开始", "gt": "其他"},
    {"text": "还没发货的话我想取消订单退款", "gt": "退换货"},
    {"text": "你们客服晚上几点下班", "gt": "其他"},
]

# Unseen boundary cases (multi-intent, complaint vs request, shipped vs not shipped),
# written after the easy holdout hit 8/8 for every version.
HOLDOUT_HARD = [
    {"text": "等了一周还没发货，算了不要了，退钱吧", "gt": "退换货"},
    {"text": "东西坏了，你们客服还不理人，我要去12315投诉", "gt": "投诉"},
    {"text": "显示已签收，可我根本没收到，人也不在家", "gt": "物流查询"},
    {"text": "还没付款，想问下这款有没有黑色", "gt": "商品咨询"},
    {"text": "付款都三天了一直显示待发货，再不发我就投诉了", "gt": "催单"},
    {"text": "衣服质量太差了，穿一次就起球", "gt": "投诉"},
    {"text": "订单能改一下收货地址吗，还没发货", "gt": "其他"},
    {"text": "包裹在转运中心卡了五天，能帮我催一下快递吗", "gt": "物流查询"},
]


def evaluate(content, item):
    label = parse_label(content)
    return {"correct": label == item["gt"] if label in LABELS else None}


VARIANTS = [
    Variant(
        "intent.v1",
        lambda item: render_messages(INTENT, 1, labels=LABELS, text=item["text"]),
        MODEL,
    ),
    Variant(
        "intent.v2",
        lambda item: render_messages(
            INTENT, 2, label_definitions=LABEL_DEFINITIONS, text=item["text"]
        ),
        MODEL,
    ),
    Variant(
        "intent.v2 + 6 few-shot",
        lambda item: render_messages(
            INTENT,
            2,
            label_definitions=LABEL_DEFINITIONS,
            examples=EXAMPLES,
            text=item["text"],
        ),
        MODEL,
    ),
]

RESULTS_DIR = (
    Path(__file__).resolve().parents[2] / "devenv_temp" / "test_results" / "week02"
)


if __name__ == "__main__":
    import contextlib
    from datetime import datetime, timezone

    if MODEL not in free_models("text"):
        raise SystemExit(
            f"{MODEL} is not in the free-quota list; pick another free model"
        )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "05b_prompt_library_eval.md"
    datasets = {
        "test set (04a, seen while writing v2)": DATASET,
        "holdout (unseen, easy)": HOLDOUT,
        "holdout (unseen, boundary cases)": HOLDOUT_HARD,
    }
    results = {
        label: run_experiment(
            f"{label}, {MODEL}", dataset, VARIANTS, evaluate, repeats=2
        )
        for label, dataset in datasets.items()
    }
    with open(out_path, "a", encoding="utf-8") as out, contextlib.redirect_stdout(out):
        print(f"\n\n{'#' * 70}")
        print(f"# RUN: {datetime.now(timezone.utc).astimezone():%Y-%m-%d %H:%M:%S %Z}")
        print(f"{'#' * 70}")
        for label, result in results.items():
            print_report(result)
            for r in result["records"]:
                if r["error"] or r["metrics"]["correct"] is not True:
                    item = datasets[label][r["item"]]
                    shown = r["error"] or r["content"]
                    print(
                        f"- {r['variant']} run{r['run']} [{item['gt']}] {item['text']} -> {shown[:40]!r}"
                    )
    save(results, RESULTS_DIR / "05b_records.json")
    print(f"Output saved to {out_path}")


"""
=== 检查题(用自己的话回答; 参考答案在 docs/notes.md §18.4) ===

1. 同时存在 intent.v1.j2 和 intent.v2.j2 两个文件, 和"用 Git 管理版本"矛盾吗? 什么时候用文件名区分版本, 什么时候只靠 Git?
2. parity test 和 snapshot test 分别防的是什么问题?
3. 改了一个模板后 snapshot test 失败了, 你应该做什么? 什么情况下直接 --update 是错的?
4. v2 在 04a 测试题上提升了 2-3 条, 在边界题 holdout 上只提升约 1 条。为什么会有这个差别?
5. 第一份 holdout 三个版本都是 8/8。这说明 v1 已经够好了吗? 这份 holdout 的问题在哪?
"""
