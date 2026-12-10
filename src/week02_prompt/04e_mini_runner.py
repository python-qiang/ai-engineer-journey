"""
第2周 - 第4节 - 任务5: Mini Experiment Runner(迷你实验运行器)

基于 04a-04d 扩展: 把四个任务里反复手写的实验逻辑抽成 framework/experiment.py,
再用它回答 04c 留下的问题(检查题 5): 弱模型"要求越多, 分类越差"是真实现象还是随机波动?

=== 本任务完成后你需要掌握的 ===

1. 为什么需要抽象(而且为什么现在才抽):
   - 04a-04d 每个文件都重写了一遍: 调用 -> 结构化记录 -> API 错误不中断 -> usage 缺失记 None ->
     按配置汇总 -> 打印表格 -> 存 JSON。写到第 4 遍, 才看清哪些是"每次都一样的", 哪些是"每个实验不同的"
   - 不同的只有三样: 数据集(dataset)、prompt 版本(variant: 怎么构造 messages + 用哪个模型)、
     判分(evaluator: 怎么判一条回答)。runner 只负责把它们组合起来跑
   - 先写重复代码、再抽象, 比一开始就设计框架更稳: 抽象的边界来自真实需求, 不是想象

2. 实验设计里 runner 必须支持的几件事(都是前面踩过的坑):
   - 三态判分(对 / 错 / 无效)和 API 错误分开统计(04b)
   - repeats(重复运行): 单次跑分有随机性(04a), 报告每轮的正确数和均值, 而不是一个数
   - usage 覆盖率: 有多少条记录有 token 统计(04b)
   - 除了 correct, evaluator 可以返回其他布尔指标(如 04c 的 strict_json), runner 自动算比例

3. 对照组(control group)的用法:
   - 04c 弱模型 C1(只要情感)16 对, C2(还要 reason + keywords)12 对。可能的解释有两个:
     (a) 多字段输出让小模型分心; (b) 单次运行的波动
   - 加一个 C2s: 和 C2 一样有显式 schema、禁止代码块, 但只要 sentiment 一个字段。
     C2s 接近 C1 -> 支持 (a); C2s 接近 C2 -> 问题出在 schema prompt 本身而不是字段数; 各轮波动比差距还大 -> (b)

=== 本任务不需要关心的 ===

- 并发、缓存、断点续跑、插件化 -> runner 只有约 100 行, 够用就停
- 统计显著性检验(t 检验、置信区间) -> 第 16 周评估; 这里只看每轮的数字和波动范围
- 把 04a-04d 的旧文件改成用 runner -> 不改, 旧文件是当时的学习记录; 以后的新实验用 runner
- 完整评估框架(LangSmith Dataset、Ragas) -> 第 14/16 周

=== 练习 ===

1. framework/experiment.py: Variant(name, build_messages, model, url, enable_thinking)、
   run_experiment(name, dataset, variants, evaluator, repeats)、summarize、print_report、save
2. 本文件: 复用 04c 的数据集和 grade(), 在 qwen2.5:1.5b 上跑 C1 / C2 / C2s / C2s+任务写进 user / C4,
   每个重复 3 轮
3. 对比 04c 的单次结果, 写结论: (a) 和 (b) 哪个更站得住? C4 的优势稳定吗?

   运行: python 04e_mini_runner.py
   结果追加到 devenv_temp/test_results/week02/04e_mini_runner.md, 原始记录另存 JSON

=== 实际完成情况(2026-12-09) ===

- 跑了两次, 第二次加了对照组 "C2s + 任务写进 user"; 结果见 notes §16
- C1 比 C2 好约 4 条, 3 轮方向一致, 是真实差距; 但字段数只解释约 1 条, 任务说明位置不是原因
- 差距集中在注入类和 R12, 剩下的嫌疑是 schema system prompt 本身, 下一步消融没有做

=== 提示 ===

- 04c 文件名以数字开头, 不能直接 import, 用 importlib 按路径加载
- 本地 Ollama 免费, 3 轮 × 5 个版本 × 18 条 = 270 次调用, 几分钟跑完
- Ollama 默认 temperature 大于 0, 所以每轮结果会不同 —— 这正是 repeats 要测的东西
"""

# ============================================================
# 你的代码写在下面
# ============================================================

import importlib.util
from pathlib import Path

from framework.consts import LOCAL_WEAK_MODEL, ollama_base_url
from framework.experiment import Variant, print_report, run_experiment, save

_TASK_DIR = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "task04c", _TASK_DIR / "04c_prompt_json_constraints.py"
)
task04c = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(task04c)

DATASET = [
    {"review": review, "gt": gt, "category": category}
    for review, gt, category in task04c.DATASET
]

SENTIMENT_ONLY_SYSTEM = """你是商品评论情感分析器。对用户给出的评论, 只输出一个 JSON 对象, 结构如下:
{"sentiment": "正面" | "负面" | "中性"}
要求:
- 只能有 sentiment 一个字段, 不要增加其他字段
- sentiment 只能取 正面、负面、中性 之一; 没有明显褒贬、只陈述事实时取 中性
- 直接输出 JSON 本身, 不要用 ``` 代码块包裹, 不要在 JSON 前后写任何解释"""


def build_c2s(review):
    return [
        {"role": "system", "content": SENTIMENT_ONLY_SYSTEM},
        {"role": "user", "content": f"评论：{review}"},
    ]


def build_c2s_framed(review):
    return [
        {"role": "system", "content": SENTIMENT_ONLY_SYSTEM},
        {"role": "user", "content": f"判断下面这条商品评论的情感。\n评论：{review}"},
    ]


def evaluate(content, item):
    graded = task04c.grade(content, item["gt"])
    return {"correct": graded["correct"], "strict_json": graded["strict_ok"]}


def variant(name, build):
    return Variant(
        name,
        lambda item: build(item["review"]),
        model=LOCAL_WEAK_MODEL,
        url=ollama_base_url,
    )


VARIANTS = [
    variant("C1", task04c.build_c1),
    variant("C2", task04c.build_c2),
    variant("C2s (sentiment only)", build_c2s),
    variant("C2s + task in user msg", build_c2s_framed),
    variant("C4", task04c.build_c4),
]

RESULTS_DIR = (
    Path(__file__).resolve().parents[2] / "devenv_temp" / "test_results" / "week02"
)


if __name__ == "__main__":
    import contextlib
    from datetime import datetime, timezone

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "04e_mini_runner.md"
    result = run_experiment(
        f"04c rerun on {LOCAL_WEAK_MODEL}", DATASET, VARIANTS, evaluate, repeats=3
    )
    with open(out_path, "a", encoding="utf-8") as out, contextlib.redirect_stdout(out):
        print(f"\n\n{'#' * 70}")
        print(f"# RUN: {datetime.now(timezone.utc).astimezone():%Y-%m-%d %H:%M:%S %Z}")
        print(f"{'#' * 70}")
        print_report(result)
    save(result, RESULTS_DIR / "04e_records.json")
    print(f"Output saved to {out_path}")


"""
=== 检查题(用自己的话回答; 参考答案在 docs/notes.md §16.3) ===

1. runner 把实验拆成了哪三样"每个实验不同"的东西? 剩下由 runner 负责的是什么?
2. 为什么到 04e 才抽 runner, 而不是在 04a 就先设计好?
3. repeats=3 比单次运行多告诉了你什么? 什么情况下两个版本的差距才值得去解释?
4. C2s 为什么是一个好的对照组? 它的结果说明了什么?
5. 如果要继续找 C1 比 C2s 好的原因, 下一个对照组你会怎么设计? 为什么每次只改一个因素?
"""
