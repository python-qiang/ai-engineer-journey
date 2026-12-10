"""
第9周 - 第5节 - 任务2: DSPy 思想入门 —— 把 prompt 当成"可编译的程序"

基于第 2 周 04a / 05b 扩展: 第 2 周的意图分类是手写 prompt + 手挑 few-shot 示例 + 手写判分, 改 prompt 靠人看失败案例。
DSPy(3.5.0)换一种思路: 你只声明"输入什么、输出什么"(Signature), 再给一个打分函数(Metric),
由优化器(Optimizer)自动决定 prompt 里放哪些示例。本任务只体验这个思路; 更强的自动优化器(MIPRO、GEPA)留到第 16 周。

=== 本任务完成后你需要掌握的 ===

1. 四个概念, 和本项目手写代码的对应:
   | DSPy | 含义 | 第 2 周手写版 |
   |---|---|---|
   | Signature | 声明输入输出字段和任务说明(docstring) | intent.v2 模板里的说明和标签定义 |
   | Module(Predict 等) | 按 Signature 生成 prompt、调模型、解析输出 | render_messages + stream_chat + parse_label |
   | Metric | 判断一次输出对不对的函数 | 04e runner 的 evaluator |
   | Optimizer(Teleprompter) | 用训练集和 Metric 自动改进 Module(选示例、改说明) | 人工挑 6 条 EXAMPLES_GOOD |
2. DSPy 自己拼 prompt: 字段名、类型、描述都会变成 prompt 的一部分(本任务把它打印出来看)
   - 输出字段用 Literal[...] 声明成枚举, DSPy 解析时会校验, 不在枚举里就算失败
3. LabeledFewShot = 从训练集里随机拿 k 条当示例; BootstrapFewShot = 先让模型在训练集上跑,
   只把"Metric 判对了"的运行轨迹留下来当示例 —— 示例是"挑"出来的, 不是人写的
4. 训练集(给优化器挑示例)/ 开发集 / 留出集必须分开: 优化器在训练集上挑, 评估只看另外两个(04a、05b 的老规矩)
5. 局限: 数据少时(本任务训练集 18 条)优化器能做的很有限; 它优化的是"在 Metric 上的分数", Metric 写错就优化错

=== 本任务不需要关心的 ===

- MIPROv2 / GEPA 等会改写说明文字的优化器 -> 第 16 周(先有评估体系, 再谈自动优化)
- DSPy 的 ChainOfThought、ReAct 模块 -> 第 2 周 04b 已经做过推理控制, 第 12 周 Agent
- DSPy 和 LangChain 混用 -> 不做, 两者是不同的抽象

=== 练习 ===

数据(全部来自第 2 周): 训练池 = 04a 的 18 条示例(EXAMPLES_GOOD 6 + TARGETED 9 + RANDOM 3); 评估 = 04a 测试题 12 条(dev)
+ 05b 的简单 holdout 8 条 + 边界题 holdout 8 条

4 个版本 × 2 个模型(qwen4-35b-a3b 关 thinking、本地 qwen2.5:1.5b) × 每个跑 2 轮:
- H:  第 2 周手写最好的版本 intent.v2 + 6 条手挑示例(stream_chat)
- D0: dspy.Predict(IntentSignature), 零样本(Signature 的 docstring 里写了标签定义)
- D1: LabeledFewShot(k=6) 从训练池随机拿 6 条
- D2: BootstrapFewShot(Metric=标签完全一致, 最多 4 条 bootstrap + 2 条 labeled)
打印: D0 生成的完整 prompt; D2 最终选中了哪些示例
结论: DSPy 零样本和手写 v2 比如何? 自动挑示例能不能追上人工挑的? 在 dev 和 holdout 上一样吗?

   运行: python 05b_dspy_intro.py
   结果追加到 devenv_temp/test_results/week09/05b_dspy_intro.md

=== 提示 ===

- dspy.LM 用自带的 lm15 引擎直连百炼(engine="lm15", base_url=...); 不能传 extra_body, 关 thinking 用 reasoning_effort="none"
  (开课探测: 不传时 qwen4-35b-a3b 默认会产生约 48 个 reasoning token)
- cache=False, 否则同一个输入第二轮直接读缓存, repeats 就没意义了
- 本地 Ollama 走它的 OpenAI 兼容接口(openai/qwen2.5:1.5b + base_url=http://localhost:11434/v1)
"""

# ============================================================
# 你的代码写在下面
# ============================================================

import importlib.util
import os
import sys
from pathlib import Path
from typing import Literal

import dspy

from framework.chat import stream_chat
from framework.consts import LOCAL_WEAK_MODEL, ollama_base_url
from framework.prompts import render_messages

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "week02_prompt"))

from common.intent_data import (
    DATASET,
    EXAMPLES,
    LABEL_DEFINITIONS,
    LABELS,
    _task04a,
    parse_label,
)

_spec = importlib.util.spec_from_file_location(
    "task05b", ROOT / "src" / "week02_prompt" / "05b_prompt_library_eval.py"
)
task05b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(task05b)

RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week09"
MODEL = "qwen4-35b-a3b"
REPEATS = 2
SPLITS = {
    "dev (04a test)": DATASET,
    "holdout easy": task05b.HOLDOUT,
    "holdout hard": task05b.HOLDOUT_HARD,
}
TRAIN = [
    {"text": t, "gt": g}
    for t, g in _task04a.EXAMPLES_GOOD
    + _task04a.EXAMPLES_TARGETED
    + _task04a.EXAMPLES_RANDOM
]

Label = Literal["退换货", "物流查询", "商品咨询", "投诉", "催单", "其他"]
assert set(Label.__args__) == set(LABELS)


class IntentSignature(dspy.Signature):
    __doc__ = (
        "判断电商客服消息的意图。标签定义:\n"
        + "\n".join(f"- {label}: {d}" for label, d in LABEL_DEFINITIONS.items())
        + "\n一条消息涉及多个意图时, 按客户最终提出的诉求选择; 没有提出诉求、只表达不满时选 投诉。"
    )

    text: str = dspy.InputField(desc="客户消息")
    label: Label = dspy.OutputField(desc="意图标签")


def make_lm(model):
    if model == LOCAL_WEAK_MODEL:
        return dspy.LM(
            f"openai/{model}",
            base_url="http://localhost:11434/v1",
            api_key="ollama",
            engine="lm15",
            cache=False,
        )
    return dspy.LM(
        f"openai/{model}",
        base_url=os.environ["API_HOST"] + "/compatible-mode/v1",
        api_key=os.environ["BEIJING_API_KEY"],
        engine="lm15",
        cache=False,
        reasoning_effort="none",
    )


def metric(example, prediction, trace=None):
    return prediction.label == example.label


def to_examples(items):
    return [
        dspy.Example(text=i["text"], label=i["gt"]).with_inputs("text") for i in items
    ]


def hand_predict(model):
    url = {"url": ollama_base_url} if model == LOCAL_WEAK_MODEL else {}

    def predict(text):
        messages = render_messages(
            "classification/intent",
            2,
            label_definitions=LABEL_DEFINITIONS,
            text=text,
            examples=EXAMPLES,
        )
        content, _, _ = stream_chat(messages, model, print_content=False, **url)
        return parse_label(content)

    return predict


def dspy_predict(program):
    def predict(text):
        try:
            return program(text=text).label
        except Exception as e:  # noqa: BLE001 - adapter parse failures count as invalid
            return f"<error {type(e).__name__}>"

    return predict


def score(predict):
    """{split: [correct count per run]}"""
    return {
        name: [
            sum(predict(item["text"]) == item["gt"] for item in items)
            for _ in range(REPEATS)
        ]
        for name, items in SPLITS.items()
    }


def build_programs(lm):
    with dspy.context(lm=lm):
        zero = dspy.Predict(IntentSignature)
        labeled = dspy.LabeledFewShot(k=6).compile(
            dspy.Predict(IntentSignature), trainset=to_examples(TRAIN)
        )
        boot = dspy.BootstrapFewShot(
            metric=metric, max_bootstrapped_demos=4, max_labeled_demos=2
        ).compile(dspy.Predict(IntentSignature), trainset=to_examples(TRAIN))
    return {
        "D0 Predict zero-shot": zero,
        "D1 LabeledFewShot k=6": labeled,
        "D2 BootstrapFewShot": boot,
    }


def show_prompt(lm, program):
    with dspy.context(lm=lm):
        program(text=DATASET[0]["text"])
    for message in lm.history[-1]["messages"]:
        print(f"--- {message['role']}\n{message['content']}")


def run_model(model):
    lm = make_lm(model)
    programs = build_programs(lm)
    results = {"H  intent.v2 + 6 hand-picked examples": score(hand_predict(model))}
    with dspy.context(lm=lm):
        for name, program in programs.items():
            results[name] = score(dspy_predict(program))
            print(".", end="", file=sys.stderr, flush=True)
    return lm, programs, results


if __name__ == "__main__":
    import contextlib
    from datetime import datetime, timezone

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "05b_dspy_intro.md"
    runs = {m: run_model(m) for m in (MODEL, LOCAL_WEAK_MODEL)}
    print(file=sys.stderr)
    with open(out_path, "a", encoding="utf-8") as out, contextlib.redirect_stdout(out):
        print(f"\n\n{'#' * 70}")
        print(
            f"# RUN: {datetime.now(timezone.utc).astimezone():%Y-%m-%d %H:%M:%S %Z}, dspy {dspy.__version__}, "
            f"train {len(TRAIN)}, repeats {REPEATS}"
        )
        print(f"{'#' * 70}\n")
        sizes = {name: len(items) for name, items in SPLITS.items()}
        print(
            "| model | version | "
            + " | ".join(f"{n} ({s})" for n, s in sizes.items())
            + " |"
        )
        print("|---|---|" + "---|" * len(sizes))
        for model, (_, _, results) in runs.items():
            for version, by_split in results.items():
                print(
                    f"| {model} | {version} | "
                    + " | ".join("/".join(map(str, v)) for v in by_split.values())
                    + " |"
                )
        lm, programs, _ = runs[MODEL]
        print(f"\n## the prompt DSPy builds for D0 ({MODEL})\n")
        show_prompt(lm, programs["D0 Predict zero-shot"])
        for model, (_, programs, _) in runs.items():
            demos = programs["D2 BootstrapFewShot"].demos
            print(f"\n## D2 demos chosen on {model}: {len(demos)}")
            for d in demos:
                print(
                    f"- {d.text} -> {d.label}  ({'bootstrapped' if d.get('augmented') else 'labeled'})"
                )
    print(f"Output saved to {out_path}")


"""
=== 检查题(用自己的话回答; 参考答案在 docs/notes.md §6.4) ===

1. 用自己的话说 Signature、Module、Metric、Optimizer 分别是什么, 各对应第 2 周你手写的哪部分?
2. DSPy 生成的 prompt 和你手写的 intent.v2 有什么不同? 为什么说"prompt 是编译出来的"?
3. BootstrapFewShot 怎么决定用哪些示例? 和第 2 周 04a 人工挑示例比, 各有什么风险?
4. 为什么训练集、开发集、留出集要分开? 如果把留出集也给优化器, 分数会怎样, 说明什么?
5. Metric 写成"回答里包含正确标签就算对", 会出什么问题?
"""
