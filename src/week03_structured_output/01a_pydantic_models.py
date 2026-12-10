"""
第3周 - 第1节 - 任务1: Pydantic 数据模型

承接 04c: 04c 用 40 行手写的 check_schema() 检查模型输出的字段、枚举、长度。
这里用 Pydantic 把同样的规则写成数据模型(review_models.py), 再拿它重判 04c 保存的原始输出。

=== 本任务完成后你需要掌握的 ===

1. Pydantic 的定位: 用 Python 类型标注描述"数据应该长什么样", 并在运行时校验
   - LangChain、FastAPI、OpenAI SDK 的结构化输出都建立在它上面(第 9、17 周会再见到)
   - 一个模型类同时得到三样东西: 校验(validate)、类型提示(IDE 补全)、JSON Schema(02a、04a 发给 API)

2. Pydantic v2 的常用写法(都在 review_models.py 里):
   - BaseModel + 类型标注; 枚举用 Enum(str, Enum), 值就是中文标签
   - Field(...) 写约束和说明: ge / le(数值范围)、min_length / max_length(字符串长度或列表长度)、description
   - @field_validator: 单个字段的自定义规则(例: 关键词不能为空、不能重复)
   - @model_validator(mode="after"): 跨字段规则(例: 5 星却是负面 -> 矛盾)。JSON Schema 表达不了这种规则,
     所以即使 API 保证了 schema, 业务校验仍然要自己做(05a 的重试要用到它)
   - ConfigDict(extra="forbid"): 多出的字段直接报错; 默认是忽略, 会把模型自己编的字段悄悄吞掉
   - 嵌套模型: ProductReview.aspects 是 list[Aspect]

3. ValidationError 怎么读:
   - e.errors() 是一个列表, 每条有 loc(哪个字段, 嵌套时是路径)、type(错误类型)、msg(说明)
   - 05a 会把这些错误原样反馈给模型, 让它修正 —— 所以错误信息要具体

4. lax(宽松) vs strict(严格)模式:
   - 默认 lax: "5" 会被转成 5, "true" 会被转成 True
   - strict=True: 类型必须完全匹配。解析 LLM 输出时通常用 lax(模型偶尔把数字写成字符串), 但要知道它在帮你转换

=== 本任务不需要关心的 ===

- Pydantic 的序列化定制(field_serializer)、泛型模型、dataclass 互转 -> 用到再查
- pydantic-settings(读环境变量配置) -> 第 17 周 FastAPI
- 把 framework 里已有的 dataclass(如 Chunk)改成 Pydantic -> 不改, 它们没有校验需求

=== 练习 ===

1. 读 review_models.py: ReviewAnalysis(和 04c 的 JSON 同形)、Aspect、ProductReview(嵌套 + 跨字段校验)
2. 运行本文件, 逐个看 demo:
   a) 合法数据 -> 模型对象, 访问字段
   b) rating=10 / sentiment="积极" / 多余字段 / 5 星负面, 看每种 ValidationError 的 loc、type、msg
   c) rating="5" 在 lax 和 strict 模式下的不同结果
   d) model_json_schema() 生成的 JSON Schema(02a 会和手写版对比)
   e) 用 ReviewAnalysis 重判 04c 保存的原始输出, 和手写 check_schema 的结论对比
3. 写结论: Pydantic 和手写校验在哪些记录上结论不同? 为什么?

   运行: python 01a_pydantic_models.py

=== 提示 ===

- model_validate(dict) 校验字典; model_validate_json(str) 直接校验 JSON 字符串(05a 会用)
- 重判 04c 需要 devenv_temp/test_results/week02/04c_records_*.json(04c 跑过才有), 没有就跳过这一步
- 04c 文件名以数字开头, 用 importlib 加载它的 parse_output
"""

# ============================================================
# 你的代码写在下面
# ============================================================

import importlib.util
import json
from collections import Counter
from pathlib import Path

from pydantic import ValidationError
from review_models import ProductReview, ReviewAnalysis

ROOT = Path(__file__).resolve().parents[2]
RECORDS_DIR = ROOT / "devenv_temp" / "test_results" / "week02"

VALID = {
    "title": "降噪耳机",
    "rating": 5,
    "sentiment": "正面",
    "summary": "音质好, 降噪明显",
    "aspects": [
        {"name": "音质", "sentiment": "正面"},
        {"name": "降噪", "sentiment": "正面"},
    ],
}

BAD_CASES = {
    "rating out of range": {**VALID, "rating": 10},
    "unknown sentiment": {**VALID, "sentiment": "积极"},
    "extra field": {**VALID, "price": 199},
    "5 stars but negative": {**VALID, "sentiment": "负面"},
    "nested aspect error": {**VALID, "aspects": [{"name": "", "sentiment": "正面"}]},
}


def show_errors(label, data):
    try:
        ProductReview.model_validate(data)
        print(f"- {label}: passed (unexpected)")
    except ValidationError as e:
        for err in e.errors():
            print(f"- {label}: loc={err['loc']} type={err['type']} msg={err['msg']}")


def demo_basics():
    print("\n--- a) valid data ---")
    review = ProductReview.model_validate(VALID)
    print(repr(review))
    print("rating + 1 =", review.rating + 1, "| first aspect:", review.aspects[0].name)

    print("\n--- b) validation errors ---")
    for label, data in BAD_CASES.items():
        show_errors(label, data)

    print("\n--- c) lax vs strict ---")
    as_string = {**VALID, "rating": "5"}
    print(
        "lax:",
        ProductReview.model_validate(as_string).rating,
        type(ProductReview.model_validate(as_string).rating),
    )
    try:
        ProductReview.model_validate(as_string, strict=True)
    except ValidationError as e:
        print("strict:", e.errors()[0]["type"], "-", e.errors()[0]["msg"])

    print("\n--- d) ReviewAnalysis.model_json_schema() ---")
    print(json.dumps(ReviewAnalysis.model_json_schema(), ensure_ascii=False, indent=1))


def load_04c_parser():
    path = ROOT / "src" / "week02_prompt" / "04c_prompt_json_constraints.py"
    spec = importlib.util.spec_from_file_location("task04c", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.parse_output


def pydantic_errors(obj):
    try:
        ReviewAnalysis.model_validate(obj)
        return []
    except ValidationError as e:
        return [
            f"{'.'.join(map(str, err['loc'])) or '<root>'}:{err['type']}"
            for err in e.errors()
        ]


def regrade_04c():
    print("\n--- e) regrade 04c outputs with ReviewAnalysis ---")
    files = sorted(RECORDS_DIR.glob("04c_records_*.json"))
    if not files:
        print("no 04c records found, skipped (run 04c first)")
        return
    parse_output = load_04c_parser()
    for path in files:
        by_config = json.loads(path.read_text(encoding="utf-8"))
        agree, total, disagreements, error_types = 0, 0, [], Counter()
        for config, records in by_config.items():
            for r in records:
                if r["error"]:
                    continue
                _, _, obj = parse_output(r["content"])
                if obj is None:
                    continue
                total += 1
                errors = pydantic_errors(obj)
                error_types.update(e.split(":")[1] for e in errors)
                if (not errors) == (not r["schema_errors"]):
                    agree += 1
                else:
                    disagreements.append((config, r["id"], r["schema_errors"], errors))
        print(f"\n{path.name}: agree {agree}/{total} (parseable records)")
        print("  pydantic error types:", dict(error_types))
        for config, rid, hand, pyd in disagreements:
            print(f"  {config} R{rid}: hand={hand} pydantic={pyd}")


if __name__ == "__main__":
    demo_basics()
    regrade_04c()


"""
=== 检查题(用自己的话回答; 参考答案在 docs/notes.md §1.4) ===

1. 去掉 extra="forbid" 后, 04c 里 C1 那些 {"情感": "正面"} 的输出会怎样? 为什么默认行为在解析 LLM 输出时危险?
2. "5 星却是负面"这条规则为什么只能写在 model_validator 里, 而不能写进 JSON Schema?
3. 解析 LLM 输出时你会用 lax 还是 strict? lax 帮你做了什么, 有什么代价?
4. e.errors() 里的 loc 和 type 分别有什么用? 05a 要把错误反馈给模型, 你会把哪些信息发回去?
5. Pydantic 和手写 check_schema 在重判 04c 时结论不完全一致。差别出在哪? 哪个更可信?
"""
