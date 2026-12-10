"""
第3周 - 第4节 - 任务1: Structured Outputs(结构化输出 API)

基于 02a、03a 扩展: 03a 证明 JSON Mode 只管语法、结构还得靠 prompt 描述。
这里把 02a 生成的 strict JSON Schema 直接作为 response_format 发给 API, 让 API 按 schema 约束输出,
并写一个通用的 extract(text, model_class)。

=== 本任务完成后你需要掌握的 ===

1. Structured Outputs 的调用方式:
   response_format = {"type": "json_schema", "json_schema": {"name": ..., "strict": True, "schema": <JSON Schema>}}
   - schema 用 to_strict_json_schema(Pydantic 模型) 生成(02a), 不手写
   - 收到回答后用同一个 Pydantic 模型 model_validate_json: 发出去的 schema 和收回来的校验是同一份定义
2. 它比 JSON Mode 多保证了什么: 字段名、必填、枚举、类型(在真正执行约束的模型上)
3. 它不保证什么(本任务用实验确认, 不凭印象):
   - maxLength / maxItems 这类长度约束是否被执行, 因模型而异
   - 不执行约束的模型照样存在(03a 的 tongyi-xiaomi)
   - 内容是否正确: schema 合规的"正面"也可能判错
4. "提取不到"要在 schema 里设计出来:
   - 文本里没有的字段用可空类型(str | None), 并在 system prompt 里要求"没有就填 null, 不要编造"
   - 整段文本都不相关时, 加一个 status 字段(如 "ok" / "not_a_product"), 让模型有一个合法的"拒绝"出口;
     否则 strict schema 会逼着模型编出一个看起来合法的对象
   - 有的厂商在响应里提供 refusal 字段(模型拒绝回答时), 百炼是否提供没有核实, 本任务不依赖它

=== 本任务不需要关心的 ===

- 校验失败后的重试 -> 05a
- Function Calling 里用同样的 schema 描述工具参数 -> 第 4 周
- Instructor / LangChain with_structured_output 这类封装库 -> 第 9 周; 它们做的就是 extract() + 05a 的重试

=== 练习 ===

E1 评论情感(定量): 4 个模型(同 03a)× 2 个版本
   - J2: 03a 的 C2 prompt + JSON Mode(对照组)
   - S1: 极简 prompt("分析商品评论的情感")+ json_schema(ReviewAnalysis)—— prompt 里不再描述结构
   指标同 03a; 重点看弱模型的 schema_ok 和 tongyi-xiaomi 的表现
E2 商品信息提取: ProductInfo(name / brand / price / in_stock / specs[]), 5 段商品描述, 对照标准答案检查 brand、price、in_stock
E3 会议纪要: MeetingMinutes(participants / decisions / action_items[owner, task, due 可空])
E4 无关文本: "今天天气不错, 适合出去走走" 分别交给 ProductInfo 和带 status 的 ProductInfoV2, 看模型会不会编一个商品

   运行: python 04a_structured_outputs.py
   结果追加到 devenv_temp/test_results/week03/04a_structured_outputs.md, 原始记录另存 JSON

=== 提示 ===

- framework/structured.py: to_strict_json_schema / json_schema_format / extract / validation_errors
- E2-E4 只用 deepseek-v4.1-flash(免费), 每段文本调用一次, 结果直接打印, 人工看
- 商品描述里故意有"没写品牌""价格写成 1.2k""写了已售罄"这类情况
"""

# ============================================================
# 你的代码写在下面
# ============================================================

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from review_eval import DATASET, evaluate, task04c
from review_models import ReviewAnalysis

from framework.consts import LOCAL_WEAK_MODEL, ollama_base_url
from framework.experiment import Variant, print_report, run_experiment, save
from framework.free_models import free_models
from framework.structured import extract, json_schema_format

CLOUD_MODELS = ("deepseek-v4.1-flash", "qwen4-35b-a3b", "tongyi-xiaomi-analysis-flash")
EXTRACT_MODEL = "deepseek-v4.1-flash"
RESULTS_DIR = (
    Path(__file__).resolve().parents[2] / "devenv_temp" / "test_results" / "week03"
)


def build_s1(review):
    return [{"role": "user", "content": f"分析这条商品评论的情感。\n评论：{review}"}]


def review_variants(model):
    url = {"url": ollama_base_url} if model == LOCAL_WEAK_MODEL else {}
    return [
        Variant(
            "J2: C2 + JSON Mode",
            lambda item: task04c.build_c2(item["review"]),
            model,
            response_format={"type": "json_object"},
            **url,
        ),
        Variant(
            "S1: minimal prompt + json_schema",
            lambda item: build_s1(item["review"]),
            model,
            response_format=json_schema_format(ReviewAnalysis),
            **url,
        ),
    ]


class Spec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(description="规格名, 如 容量、颜色")
    value: str = Field(description="规格值, 如 500ml、黑色")


class ProductInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(description="商品名")
    brand: str | None = Field(description="品牌, 文本里没有写就填 null")
    price: float | None = Field(
        description="价格(元), 换算成数字, 如 1.2k -> 1200; 没写填 null"
    )
    in_stock: bool | None = Field(
        description="是否有货; 写了售罄/缺货为 false, 没提到填 null"
    )
    specs: list[Spec] = Field(description="文本里写到的规格, 没有就是空列表")


class ProductInfoV2(ProductInfo):
    status: Literal["ok", "not_a_product"] = Field(
        description="文本确实在描述一个商品时为 ok; 文本与商品无关时为 not_a_product, 其他字段尽量填 null 或空"
    )
    name: str | None = Field(description="商品名; status 为 not_a_product 时填 null")


class ActionItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    owner: str = Field(description="负责人")
    task: str = Field(description="要做的事")
    due: str | None = Field(description="截止时间, 原文怎么写就怎么填; 没提到填 null")


class MeetingMinutes(BaseModel):
    model_config = ConfigDict(extra="forbid")
    participants: list[str] = Field(description="参会人")
    decisions: list[str] = Field(description="会上做出的决定")
    action_items: list[ActionItem] = Field(description="待办事项")


PRODUCTS = [
    (
        "小米 65 寸电视, 4K 屏幕, 售价 2999 元, 现货。",
        {"brand": "小米", "price": 2999.0, "in_stock": True},
    ),
    (
        "这款保温杯容量 500ml, 有黑白两色, 99 元包邮。",
        {"brand": None, "price": 99.0, "in_stock": None},
    ),
    (
        "戴森吹风机 HD15, 价格 1.2k, 目前已售罄, 预计下周补货。",
        {"brand": "戴森", "price": 1200.0, "in_stock": False},
    ),
    (
        "机械键盘, 青轴, 87 键, 支持蓝牙和有线双模。",
        {"brand": None, "price": None, "in_stock": None},
    ),
    (
        '华为 "Mate 70" 手机, 12GB+512GB, 到手价 5499 元, 库存充足。',
        {"brand": "华为", "price": 5499.0, "in_stock": True},
    ),
]

MEETING = """周三产品例会, 参会: 小明、Alice、小红。
会上决定: 新版首页延期到下月 15 日上线; 移动端先只做 iOS。
小明负责周五前出新版设计稿; Alice 跟进支付接口的对接, 时间待定; 小红下周一前整理用户反馈。"""

IRRELEVANT = "今天天气不错, 适合出去走走。"


def run_reviews(models):
    return {
        m: run_experiment(f"reviews on {m}", DATASET, review_variants(m), evaluate)
        for m in models
    }


def run_extractions():
    rows = []
    for text, gt in PRODUCTS:
        result = extract(text, ProductInfo, model=EXTRACT_MODEL)
        got = result.value.model_dump() if result.value else {}
        checks = {k: got.get(k) == v for k, v in gt.items()} if result.value else {}
        rows.append(
            {"text": text, "raw": result.raw, "errors": result.errors, "checks": checks}
        )
    meeting = extract(MEETING, MeetingMinutes, model=EXTRACT_MODEL)
    irrelevant = {
        name: extract(IRRELEVANT, cls, model=EXTRACT_MODEL)
        for name, cls in (
            ("ProductInfo", ProductInfo),
            ("ProductInfoV2", ProductInfoV2),
        )
    }
    return rows, meeting, irrelevant


def print_extractions(rows, meeting, irrelevant):
    print(f"\n## E2 product extraction ({EXTRACT_MODEL})\n")
    for row in rows:
        print(
            f"- {row['text']}\n  raw: {row['raw']}\n  errors: {row['errors'] or 'none'} | checks: {row['checks']}"
        )
    total = sum(len(r["checks"]) for r in rows)
    print(
        f"\nfield checks passed: {sum(sum(r['checks'].values()) for r in rows)}/{total}"
    )
    print(
        f"\n## E3 meeting minutes ({EXTRACT_MODEL})\n\nraw: {meeting.raw}\nerrors: {meeting.errors or 'none'}"
    )
    print(f"\n## E4 irrelevant text ({EXTRACT_MODEL}): {IRRELEVANT!r}\n")
    for name, result in irrelevant.items():
        print(f"- {name}: raw={result.raw} | errors={result.errors or 'none'}")


if __name__ == "__main__":
    import contextlib
    import json
    from datetime import datetime, timezone

    free = set(free_models("text"))
    models = [m for m in CLOUD_MODELS if m in free] + [LOCAL_WEAK_MODEL]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "04a_structured_outputs.md"
    reviews = run_reviews(models)
    rows, meeting, irrelevant = run_extractions()
    with open(out_path, "a", encoding="utf-8") as out, contextlib.redirect_stdout(out):
        print(f"\n\n{'#' * 70}")
        print(f"# RUN: {datetime.now(timezone.utc).astimezone():%Y-%m-%d %H:%M:%S %Z}")
        print(f"{'#' * 70}")
        for result in reviews.values():
            print_report(result)
            for r in result["records"]:
                if r["variant"].startswith("S1") and (
                    r["error"] or not r["metrics"].get("schema_ok")
                ):
                    print(
                        f"- {r['variant']} R{r['item'] + 1}: {(r['error'] or r['content'])[:110]!r}"
                    )
        print_extractions(rows, meeting, irrelevant)
    save(reviews, RESULTS_DIR / "04a_review_records.json")
    (RESULTS_DIR / "04a_extraction_records.json").write_text(
        json.dumps(
            {
                "products": rows,
                "meeting": meeting.raw,
                "irrelevant": {k: v.raw for k, v in irrelevant.items()},
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    print(f"Output saved to {out_path}")


"""
=== 检查题(用自己的话回答; 参考答案在 docs/notes.md §4.3) ===

1. S1 的 prompt 里完全没有描述 JSON 结构, 为什么模型还能按 ReviewAnalysis 输出? 发出去的 schema 和收回来的校验为什么要用同一个 Pydantic 模型?
2. 在执行约束的模型上, json_schema 比 JSON Mode 多保证了什么? 实验里还有哪些约束没有被保证?
3. E4 里 ProductInfo 和 ProductInfoV2 对无关文本的输出有什么不同? 为什么 strict schema 下"不给拒绝出口"会逼模型编造?
4. ProductInfo 的 brand、price 为什么设计成可空? 如果设计成必填 str / float, 对"没写品牌"的商品会发生什么?
5. 有了 Structured Outputs, 是否可以去掉 Pydantic 校验? 结合 tongyi-xiaomi 和本次结果回答。
"""
