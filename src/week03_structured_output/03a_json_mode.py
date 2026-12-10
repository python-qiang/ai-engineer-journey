"""
第3周 - 第3节 - 任务1: JSON Mode

基于 04c 扩展: 同样 18 条评论、同样的 prompt(04c 的 C1 / C2), 只多加一个参数 response_format={"type": "json_object"},
看 JSON Mode 能解决 04c 里的哪些问题、解决不了哪些。

=== 本任务完成后你需要掌握的 ===

1. JSON Mode 保证什么: 输出是**语法合法**的 JSON(能被 json.loads 解析)
   - 解决 04c 的 ```json 围栏、JSON 前后的解释文字、未转义的引号
2. JSON Mode 不保证什么: 结构
   - 字段名、字段个数、枚举值、甚至顶层是对象还是数组, 都还是模型说了算(开课探测里 qwen4-max 返回了顶层数组)
   - 所以 prompt 里仍然要描述结构(C2), 拿到结果仍然要用 Pydantic 校验
3. 厂商的附加规则: 百炼上 qwen / deepseek 系列要求 messages 里出现 "json" 字样, 否则 HTTP 400(开课探测)
   - 这类规则各家不同, 写进代码前先查文档或探测, 不要凭印象
4. "接受参数"不等于"执行约束": 部分模型收下 response_format 不报错, 输出却完全不受影响
   - 判断约束是否生效, 看输出, 不看接口有没有报错

=== 本任务不需要关心的 ===

- json_schema 方式的 Structured Outputs -> 04a
- 校验失败后的重试 -> 05a
- JSON Mode 的底层实现(约束解码) -> 了解"服务端限制了能生成的 token"即可

=== 练习 ===

对 4 个模型(deepseek-v4.1-flash、qwen4-35b-a3b、tongyi-xiaomi-analysis-flash、本地 qwen2.5:1.5b), 跑 3 个版本:
- P0: 04c 的 C1 prompt, 不开 JSON Mode(对照组: 当天重跑, 避免拿两天前的结果比)
- J1: C1 prompt + JSON Mode(prompt 只说"用 JSON 返回", 不描述结构)
- J2: C2 prompt(显式 schema 描述)+ JSON Mode
指标: json_syntax(原样能解析)/ json_object(顶层是对象)/ schema_ok(通过 ReviewAnalysis)/ correct

写结论:
- JSON Mode 把哪一层的分数拉满了? 哪一层没动?
- J1 和 J2 的差别说明了什么?
- tongyi-xiaomi 的结果和别的模型有什么不同? 这对"上线前要测什么"有什么启发?

   运行: python 03a_json_mode.py
   结果追加到 devenv_temp/test_results/week03/03a_json_mode.md, 原始记录另存 JSON

=== 提示 ===

- framework/experiment.py 的 Variant 新增了 response_format 字段
- 判分在 review_eval.py: 复用 04c 的宽松解析和标签提取, 结构校验换成 Pydantic 的 ReviewAnalysis
- 04c 的 C1 prompt 里本来就有"JSON"字样, 所以不会触发百炼的 400
"""

# ============================================================
# 你的代码写在下面
# ============================================================

from pathlib import Path

from review_eval import DATASET, evaluate, task04c

from framework.consts import LOCAL_WEAK_MODEL, ollama_base_url
from framework.experiment import Variant, print_report, run_experiment, save
from framework.free_models import free_models

CLOUD_MODELS = ("deepseek-v4.1-flash", "qwen4-35b-a3b", "tongyi-xiaomi-analysis-flash")
JSON_OBJECT = {"type": "json_object"}
RESULTS_DIR = (
    Path(__file__).resolve().parents[2] / "devenv_temp" / "test_results" / "week03"
)


def variants_for(model):
    url = {"url": ollama_base_url} if model == LOCAL_WEAK_MODEL else {}
    return [
        Variant(
            "P0: C1, no JSON Mode",
            lambda item: task04c.build_c1(item["review"]),
            model,
            **url,
        ),
        Variant(
            "J1: C1 + JSON Mode",
            lambda item: task04c.build_c1(item["review"]),
            model,
            response_format=JSON_OBJECT,
            **url,
        ),
        Variant(
            "J2: C2 + JSON Mode",
            lambda item: task04c.build_c2(item["review"]),
            model,
            response_format=JSON_OBJECT,
            **url,
        ),
    ]


if __name__ == "__main__":
    import contextlib
    from datetime import datetime, timezone

    free = set(free_models("text"))
    models = [m for m in CLOUD_MODELS if m in free] + [LOCAL_WEAK_MODEL]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "03a_json_mode.md"
    results = {
        m: run_experiment(f"JSON Mode on {m}", DATASET, variants_for(m), evaluate)
        for m in models
    }
    with open(out_path, "a", encoding="utf-8") as out, contextlib.redirect_stdout(out):
        print(f"\n\n{'#' * 70}")
        print(f"# RUN: {datetime.now(timezone.utc).astimezone():%Y-%m-%d %H:%M:%S %Z}")
        print(f"{'#' * 70}")
        skipped = [m for m in CLOUD_MODELS if m not in free]
        if skipped:
            print(f"skipped (not free): {skipped}")
        for result in results.values():
            print_report(result)
            for r in result["records"]:
                if (
                    r["error"]
                    or not r["metrics"].get("schema_ok")
                    or r["metrics"]["correct"] is not True
                ):
                    shown = r["error"] or r["content"]
                    print(f"- {r['variant']} R{r['item'] + 1}: {shown[:110]!r}")
    save(results, RESULTS_DIR / "03a_records.json")
    print(f"Output saved to {out_path}")


"""
=== 检查题(用自己的话回答; 参考答案在 docs/notes.md §3.3) ===

1. JSON Mode 解决了 04c 里的哪几类失败? 举一个它解决不了的。
2. J1 只说"用 JSON 返回", 为什么 schema_ok 仍然很低? 想让 schema_ok 提高, 你会改 prompt 还是改参数?
3. 百炼要求 messages 里出现 "json" 字样。如果你的 prompt 模板里没有这个词, 线上会发生什么? 应该在哪一层防住?
4. tongyi-xiaomi 在开了 JSON Mode 后表现如何? 如果只看"接口有没有报错", 你会得出什么错误结论?
5. 有了 JSON Mode, 04c 里写的宽松解析(剥围栏、截取 {...})还需要吗?
"""
