"""
第9周 - 第2节 - 任务1: Prompt Templates 与结构化输出

基于 01a 扩展, 把前面手写的两样东西换成 LangChain 的写法, 并和手写版逐项对比:
- 第 2 周 05b 的意图分类模板(Jinja2, src/prompts/classification/intent.v2.j2) -> ChatPromptTemplate
- 第 3 周的结构化输出(json_schema + Pydantic 校验) -> with_structured_output / PydanticOutputParser

=== 本任务完成后你需要掌握的 ===

1. ChatPromptTemplate 的三种模板语法: f-string(默认, 只有 {变量}) / mustache / jinja2
   - f-string 没有循环和条件: 标签列表要先在 Python 里拼成字符串, "有 context 才加 <context> 块"要自己判断
   - few-shot 示例用 MessagesPlaceholder 放一串 user / assistant 消息(和 05b 模板里的 [[user]] / [[assistant]] 一样)
   - LangChain 的 jinja2 格式用的是 SandboxedEnvironment(沙箱环境), 比第 2 周 05a 的普通 Environment 安全(05a 演示过 SSTI)
2. 迁移模板要做 parity test(一致性测试): 新旧两版渲染出的 messages 逐字相同, 才能说"只换了写法、没改 prompt"
3. 结构化输出的三种 LangChain 写法:
   - model.with_structured_output(Model, method="json_schema"): 走 API 的 response_format(= 第 3 周 04a)
   - method="function_calling": 把 schema 包装成一个"工具", 让模型调用它(= 第 4 周的 tools); **ChatOpenAI 的默认值就是它**
   - PydanticOutputParser: 不用 API 约束, 把格式说明(get_format_instructions)写进 prompt, 再解析(= 第 2 周 04c 的纯 prompt + 第 3 周校验)
4. include_raw=True: 拿到原始回复和解析错误, 而不是解析失败就抛异常; 生产里要用它记录失败样本(第 3 周 §5.5 的日志)
5. 封装库省掉的是样板代码, 不是问题: schema 不被模型遵守(第 3 周 deepseek 不守 maxLength)时, 换成 LangChain 也一样

=== 本任务不需要关心的 ===

- 校验失败后的反馈重试: LangChain 有 OutputFixingParser / RetryOutputParser(在 langchain-classic), 本周不用,
  第 3 周的 extract_with_retry 已经手写过
- 模板放在哪个目录、怎么版本管理: 沿用第 2 周 05b 的 src/prompts/

=== 练习 ===

Part A 模板迁移: 用 ChatPromptTemplate 写 intent v2 的两个版本(f-string + MessagesPlaceholder / jinja2 格式),
   在 4 种组合(有无 examples × 有无 context)× 3 条消息上, 和 render_messages("classification/intent", 2) 逐字对比

Part B 结构化输出 4 种写法 × 3 个模型(deepseek-v4.1-flash、qwen4-35b-a3b、本地 qwen2.5:1.5b) × 04c 的 18 条评论:
- H:  第 3 周写法(stream_chat + json_schema_format 严格 schema + Pydantic 校验), 当天重跑做对照
- JS: with_structured_output(ReviewAnalysis, method="json_schema", include_raw=True)
- FC: with_structured_output(ReviewAnalysis, method="function_calling", include_raw=True)
- P:  PydanticOutputParser, format instructions 放在 system prompt, 不开任何 API 约束
prompt 都用第 3 周 04a 的 S1 极简 prompt(只说"分析这条商品评论的情感"), 让 schema 自己承担约束
指标: parsed(拿到通过 ReviewAnalysis 校验的对象)/ correct(情感对)/ prompt tokens / 失败原因

   运行: python 02a_prompts_and_parsers.py [A|B]   (默认都跑)
   结果追加到 devenv_temp/test_results/week09/02a_prompts_and_parsers.md

=== 提示 ===

- ChatOpenAI 的 with_structured_output 默认 method="function_calling", ChatOllama 默认 "json_schema"(读源码确认的)
- with_structured_output 是一个 Runnable, 可以直接接在 prompt 后面: prompt | model.with_structured_output(...)
- usage 在 include_raw 的 raw(AIMessage).usage_metadata 里
"""

# ============================================================
# 你的代码写在下面
# ============================================================

import json
import sys
import time
from pathlib import Path

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from pydantic import ValidationError

from framework.chat import stream_chat
from framework.consts import LOCAL_WEAK_MODEL, ollama_base_url
from framework.lc import chat_model
from framework.prompts import render_messages
from framework.structured import json_schema_format, validation_errors

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "src" / "week02_prompt"),
    str(ROOT / "src" / "week03_structured_output"),
]

from common.intent_data import DATASET as INTENT_DATA
from common.intent_data import EXAMPLES, LABEL_DEFINITIONS
from review_eval import DATASET as REVIEWS
from review_models import ReviewAnalysis

RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week09"
MODELS = ("deepseek-v4.1-flash", "qwen4-35b-a3b", LOCAL_WEAK_MODEL)

# ---------- Part A: intent v2 as ChatPromptTemplate ----------

INTENT_SYSTEM = (
    "你是电商客服的意图分类器。判断客户消息的意图, 从以下标签中选一个, 只返回标签本身, 不要解释。\n"
    "{definitions}\n"
    "一条消息涉及多个意图时, 按客户最终提出的诉求选择; 没有提出诉求、只表达不满时选 投诉。"
)
INTENT_FSTRING = ChatPromptTemplate.from_messages(
    [
        ("system", INTENT_SYSTEM),
        MessagesPlaceholder("examples", optional=True),
        ("user", "{context_block}客户消息：{text}"),
    ]
)
INTENT_JINJA = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "你是电商客服的意图分类器。判断客户消息的意图, 从以下标签中选一个, 只返回标签本身, 不要解释。\n"
                "{% for label, d in label_definitions.items() %}- {{ label }}: {{ d }}\n{% endfor %}"
                "一条消息涉及多个意图时, 按客户最终提出的诉求选择; 没有提出诉求、只表达不满时选 投诉。"
            ),
        ),
        MessagesPlaceholder("examples", optional=True),
        (
            "user",
            "{% if context %}<context>\n{{ context }}\n</context>\n{% endif %}客户消息：{{ text }}",
        ),
    ],
    template_format="jinja2",
)


def example_messages(examples):
    messages = []
    for example in examples:
        messages += [
            HumanMessage(f"客户消息：{example['text']}"),
            AIMessage(example["label"]),
        ]
    return messages


def fstring_inputs(text, examples=None, context=None):
    return {
        "definitions": "\n".join(
            f"- {label}: {d}" for label, d in LABEL_DEFINITIONS.items()
        ),
        "examples": example_messages(examples or []),
        "context_block": f"<context>\n{context}\n</context>\n" if context else "",
        "text": text,
    }


def as_dicts(prompt_value):
    roles = {"system": "system", "human": "user", "ai": "assistant"}
    return [
        {"role": roles[m.type], "content": m.content}
        for m in prompt_value.to_messages()
    ]


def part_a():
    print("\n## Part A: intent v2 template, Jinja file vs ChatPromptTemplate\n")
    rows = []
    for item in INTENT_DATA[:3]:
        for with_examples in (False, True):
            for context in (None, "订单 ORD-482913 已签收 3 天"):
                kwargs = {"label_definitions": LABEL_DEFINITIONS, "text": item["text"]}
                if with_examples:
                    kwargs["examples"] = EXAMPLES
                if context:
                    kwargs["context"] = context
                expected = render_messages("classification/intent", 2, **kwargs)
                fstring = as_dicts(
                    INTENT_FSTRING.invoke(
                        fstring_inputs(
                            item["text"], EXAMPLES if with_examples else None, context
                        )
                    )
                )
                jinja = as_dicts(
                    INTENT_JINJA.invoke(
                        {
                            "label_definitions": LABEL_DEFINITIONS,
                            "text": item["text"],
                            "context": context or "",
                            "examples": example_messages(
                                EXAMPLES if with_examples else []
                            ),
                        }
                    )
                )
                rows.append(
                    (
                        with_examples,
                        bool(context),
                        fstring == expected,
                        jinja == expected,
                        expected,
                        fstring,
                        jinja,
                    )
                )
    print(
        "| examples | context | f-string == Jinja file | jinja2 format == Jinja file |"
    )
    print("|---|---|---|---|")
    for with_examples in (False, True):
        for has_context in (False, True):
            group = [r for r in rows if r[0] == with_examples and r[1] == has_context]
            print(
                f"| {with_examples} | {has_context} | {sum(r[2] for r in group)}/{len(group)} | "
                f"{sum(r[3] for r in group)}/{len(group)} |"
            )
    for r in rows:
        for name, got in (("f-string", r[5]), ("jinja2", r[6])):
            if got != r[4]:
                diff = (
                    next(
                        i
                        for i, (a, b) in enumerate(zip(got, r[4], strict=False))
                        if a != b
                    )
                    if len(got) == len(r[4])
                    else None
                )
                print(
                    f"\nfirst mismatch ({name}, examples={r[0]}, context={r[1]}): message #{diff}"
                    f"\n  expected: {r[4][diff]['content']!r}\n  got:      {got[diff]['content']!r}"
                    if diff is not None
                    else f"\n{name}: message count {len(got)} vs {len(r[4])}"
                )
                break
    print(
        f"\ninput variables: f-string {sorted(INTENT_FSTRING.input_variables)}, "
        f"jinja2 {sorted(INTENT_JINJA.input_variables)}"
    )
    try:
        INTENT_FSTRING.invoke({"text": "x"})
    except KeyError as e:
        print(f"missing variable (f-string): KeyError {str(e)[:120]}")
    try:
        system = (
            INTENT_JINJA.invoke({"text": "x", "context": ""}).to_messages()[0].content
        )
        print(
            f"missing variable (jinja2 format): no error, system prompt rendered as {system[:80]!r}..."
        )
    except Exception as e:  # noqa: BLE001 - we want to see what happens
        print(f"missing variable (jinja2 format): {type(e).__name__}: {str(e)[:120]}")
    payload = "{{ ''.__class__.__mro__[1].__subclasses__() | length }}"
    try:
        tpl = ChatPromptTemplate.from_messages(
            [("user", payload)], template_format="jinja2"
        )
        print(
            f"SSTI payload as template (sandbox): {tpl.invoke({}).to_messages()[0].content[:80]!r}"
        )
    except Exception as e:  # noqa: BLE001 - the sandbox is expected to refuse
        print(f"SSTI payload as template (sandbox): {type(e).__name__}: {str(e)[:100]}")
    user_text = (
        INTENT_JINJA.invoke({"label_definitions": {}, "text": payload, "context": ""})
        .to_messages()[-1]
        .content
    )
    print(
        f"SSTI payload as a variable value: rendered literally = {payload in user_text}"
    )


# ---------- Part B: structured output four ways ----------

S1 = "分析这条商品评论的情感。\n评论：{review}"
POP_PARSER = PydanticOutputParser(pydantic_object=ReviewAnalysis)
POP_PROMPT = ChatPromptTemplate.from_messages(
    [("system", "{format_instructions}"), ("user", S1)]
).partial(format_instructions=POP_PARSER.get_format_instructions())


def run_handwritten(model, review):
    url = {"url": ollama_base_url} if model == LOCAL_WEAK_MODEL else {}
    raw, usage, _ = stream_chat(
        [{"role": "user", "content": S1.format(review=review)}],
        model,
        print_content=False,
        response_format=json_schema_format(ReviewAnalysis),
        **url,
    )
    errors = validation_errors(raw, ReviewAnalysis)
    parsed = None if errors else ReviewAnalysis.model_validate_json(raw)
    return (
        parsed,
        raw,
        (usage or {}).get("prompt_tokens"),
        errors[0]["msg"] if errors else None,
    )


def run_structured(model, review, method):
    chain = ChatPromptTemplate.from_messages([("user", S1)]) | chat_model(
        model
    ).with_structured_output(ReviewAnalysis, method=method, include_raw=True)
    out = chain.invoke({"review": review})
    raw = out["raw"]
    text = raw.content or json.dumps(
        [c["args"] for c in raw.tool_calls], ensure_ascii=False
    )
    error = out["parsing_error"]
    if out["parsed"] is None and error is None:
        error = "parsed is None (no tool call / empty reply)"
    return (
        out["parsed"],
        text,
        (raw.usage_metadata or {}).get("input_tokens"),
        None if error is None else f"{type(error).__name__}: {str(error)[:90]}",
    )


def run_parser(model, review):
    message = (POP_PROMPT | chat_model(model)).invoke({"review": review})
    try:
        parsed, error = POP_PARSER.invoke(message), None
    except OutputParserException as e:
        parsed, error = None, f"OutputParserException: {str(e).splitlines()[0][:90]}"
    return (
        parsed,
        message.content,
        (message.usage_metadata or {}).get("input_tokens"),
        error,
    )


WAYS = {
    "H  handwritten json_schema": run_handwritten,
    "JS with_structured_output json_schema": lambda m, r: run_structured(
        m, r, "json_schema"
    ),
    "FC with_structured_output function_calling": lambda m, r: run_structured(
        m, r, "function_calling"
    ),
    "P  PydanticOutputParser": run_parser,
}


def part_b():
    print(
        "\n## Part B: structured output, 4 ways x 3 models x 18 reviews (S1 minimal prompt)\n"
    )
    records = []
    for model in MODELS:
        for way, fn in WAYS.items():
            for index, item in enumerate(REVIEWS):
                start = time.perf_counter()
                try:
                    parsed, raw, prompt_tokens, error = fn(model, item["review"])
                except (RuntimeError, ValidationError, Exception) as e:  # noqa: BLE001 - record every failure kind
                    parsed, raw, prompt_tokens, error = (
                        None,
                        "",
                        None,
                        f"{type(e).__name__}: {str(e)[:90]}",
                    )
                records.append(
                    {
                        "model": model,
                        "way": way,
                        "item": index,
                        "parsed": parsed is not None,
                        "correct": parsed is not None
                        and parsed.sentiment.value == item["gt"],
                        "prompt_tokens": prompt_tokens,
                        "error": error,
                        "raw": raw,
                        "latency": time.perf_counter() - start,
                    }
                )
                print(".", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    print("| model | way | parsed | correct | avg prompt tokens | avg latency (s) |")
    print("|---|---|---|---|---|---|")
    for model in MODELS:
        for way in WAYS:
            rows = [r for r in records if r["model"] == model and r["way"] == way]
            tokens = [r["prompt_tokens"] for r in rows if r["prompt_tokens"]]
            print(
                f"| {model} | {way} | {sum(r['parsed'] for r in rows)}/18 | {sum(r['correct'] for r in rows)}/18 | "
                f"{sum(tokens) / len(tokens) if tokens else 0:.0f} | {sum(r['latency'] for r in rows) / 18:.1f} |"
            )
    print("\nfailure reasons (first 3 per model x way):")
    for model in MODELS:
        for way in WAYS:
            bad = [
                r
                for r in records
                if r["model"] == model and r["way"] == way and not r["parsed"]
            ]
            for r in bad[:3]:
                print(
                    f"- {model} | {way} | R{r['item'] + 1}: {r['error']} | raw={r['raw'][:80]!r}"
                )
    return records


if __name__ == "__main__":
    import contextlib
    from datetime import datetime, timezone

    parts = sys.argv[1:] or ["A", "B"]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "02a_prompts_and_parsers.md"
    with open(out_path, "a", encoding="utf-8") as out, contextlib.redirect_stdout(out):
        print(f"\n\n{'#' * 70}")
        print(
            f"# RUN: {datetime.now(timezone.utc).astimezone():%Y-%m-%d %H:%M:%S %Z}, parts={parts}"
        )
        print(f"{'#' * 70}")
        if "A" in parts:
            part_a()
        if "B" in parts:
            records = part_b()
            (RESULTS_DIR / "02a_records.json").write_text(
                json.dumps(records, ensure_ascii=False, indent=1)
            )
    print(f"Output saved to {out_path}")


"""
=== 检查题(用自己的话回答; 参考答案在 docs/notes.md §2.4) ===

1. 05b 的 Jinja 模板里有 for 循环和 if 判断, 换成 f-string 的 ChatPromptTemplate 后, 这些逻辑去哪了?
2. 迁移模板时为什么要做逐字对比? "模型回答一样"能不能代替它?
3. with_structured_output 的 json_schema 和 function_calling 两种 method, 请求里分别发了什么? 为什么结果可能不同?
4. PydanticOutputParser 没有任何 API 约束, 它的可靠性取决于什么? 什么时候你还会选它?
5. 第 3 周 deepseek 在 json_schema 下不守 maxLength, 用 with_structured_output 能解决吗? 为什么?
"""
