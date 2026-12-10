"""
第4周 - 第1节 - 任务1: Function Calling 的通信流程

Function Calling(函数调用, 也叫 tool calling 工具调用)不是"模型执行了你的函数", 而是一个三步握手:
1. 你在请求里用 tools 参数告诉模型有哪些函数可用(只是一份说明书)
2. 模型回一条 assistant 消息, 里面是 tool_calls: 想调哪个函数、参数是什么(JSON 字符串)
3. **你自己**执行函数, 把结果放进 role="tool" 的消息(用 tool_call_id 对上号)发回去, 模型再给出最终回答

时序图(Mermaid 版见 docs/notes.md §1):
    user ──问题──> 你的程序 ──messages + tools──> 模型
                   你的程序 <──assistant(tool_calls)── 模型
                   你的程序: 执行 get_weather("北京")
                   你的程序 ──... + tool(result)──> 模型
    user <──回答── 你的程序 <──assistant(content)── 模型

=== 本任务完成后你需要掌握的 ===

1. 消息流: user -> assistant(tool_calls) -> tool(tool_call_id + content) -> assistant(最终回答)
   - assistant(tool_calls) 这条消息必须原样放回历史, 否则模型不知道那条 tool 结果在回答什么
   - tool 的 content 是字符串; 结构化结果用 json.dumps(..., ensure_ascii=False)
2. 流式下的 tool_calls 是分片到达的: 第一片带 id 和 name, 后面只有 arguments 的片段, 要按 index 拼接
   - 已经补进 framework/chat.py 的 stream_chat(tool_calls=[] 传一个空列表进去, 返回后里面就是拼好的调用)
3. tool_choice 的四种取值和它们的风险
   - "auto": 模型自己决定; "none": 禁止调用; "required": 必须调某个工具; {"type":"function","function":{"name":...}}: 必须调指定工具
   - 强制调用(required / 指定函数)时, 问题根本用不到工具, 模型也会**编参数**
   - 不是每个模型都执行 tool_choice: 代码里要检查结果, 不能假设参数生效
4. 工具协议要自己守住: 百炼对漏掉 tool 消息、tool_call_id 写错都不报错(开课探测),
   错误的历史只会让模型答得莫名其妙。framework/tools.py 的 check_tool_protocol 在发送前检查

=== 本任务不需要关心的 ===

- 工具参数 schema 怎么写好 -> 02a
- 注册表、自动调度、并行执行、错误处理 -> 03a
- 多轮循环(模型连续调用多次工具) -> 04a
- thinking 模式下要不要回传 reasoning_content: 开课探测 4 个模型不回传也正常, 本周不回传

=== 练习 ===

Part A 手动走一遍握手(qwen4-35b-a3b):
- 第 1 步用 httpx 直接发非流式请求, 打印原始 JSON, 找到 choices[0].message.tool_calls
- 第 2 步用 stream_chat 再发一次, 对比流式拼出来的 tool_calls 和非流式的是否一致
- 第 3 步手动构造 tool 消息, 把"晴 25 度"发回去, 打印最终回答

Part B tool_choice 实验(7 个免费模型 + 本地 qwen2.5:1.5b):
- 工具: get_weather / get_stock_price; 问题: 问天气 / 问股价 / "介绍一下你自己"(不需要工具)
- 4 种 tool_choice × 3 个问题, 记录每次: 调了哪些工具、参数、finish_reason、有没有正文
- 判断 tool_choice 是否被执行:
  auto 看"该调就调、不该调不调"; none 看"没调"; required 看"调了"; 指定函数看"只调了 get_stock_price"
- 额外记: 问"介绍自己"时被强制调用, 模型编了什么参数

Part C 协议检查: 构造 3 种坏历史(漏 tool 消息 / tool_call_id 写错 / tool 消息插在 user 后面),
发给百炼看是否报错, 再用 check_tool_protocol 检查

   运行: python 01a_message_flow.py [A|B|C]   (默认全跑)
   结果追加到 devenv_temp/test_results/week04/01a_message_flow.md

=== 提示 ===

- 工具是假的(返回写死的数据), 本周的重点是协议和调度, 不是真的查天气
- stream_chat 拼接逻辑: 按 index 合并, 第一个出现的 id/name 留下, arguments 逐片追加
- finish_reason="tool_calls" 不代表 tool_calls 非空(开课探测里 tongyi-xiaomi 就返回过空列表), 以 tool_calls 为准
"""

# ============================================================
# 你的代码写在下面
# ============================================================

import json
import os
import sys
from pathlib import Path

import httpx

from framework.chat import stream_chat
from framework.consts import (
    LOCAL_WEAK_MODEL,
    beijing_openai_base_http_api_url,
    ollama_base_url,
)
from framework.free_models import free_models
from framework.tools import check_tool_protocol

RESULTS_DIR = (
    Path(__file__).resolve().parents[2] / "devenv_temp" / "test_results" / "week04"
)
DEMO_MODEL = "qwen4-35b-a3b"

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "查询某个城市当前的天气",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "城市名, 如 北京"}
            },
            "required": ["city"],
        },
    },
}
STOCK_TOOL = {
    "type": "function",
    "function": {
        "name": "get_stock_price",
        "description": "查询某只股票当前的价格",
        "parameters": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "股票代码, 如 AAPL"}
            },
            "required": ["symbol"],
        },
    },
}

QUESTIONS = {
    "weather": "北京现在天气怎么样?",
    "stock": "AAPL 现在多少钱一股?",
    "no_tool": "你好, 介绍一下你自己",
}
TOOL_CHOICES = {
    "auto": "auto",
    "none": "none",
    "required": "required",
    "named": {"type": "function", "function": {"name": "get_stock_price"}},
}
EXPECTED_AUTO = {
    "weather": ["get_weather"],
    "stock": ["get_stock_price"],
    "no_tool": [],
}


def get_weather(city: str) -> dict:
    return {"city": city, "condition": "晴", "temp_c": 25}


def url_for(model: str) -> str:
    return (
        ollama_base_url
        if model == LOCAL_WEAK_MODEL
        else beijing_openai_base_http_api_url
    )


def post_raw(model: str, messages: list[dict], **extra) -> dict:
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {os.environ['BEIJING_API_KEY']}",
    }
    payload = {"model": model, "messages": messages, "enable_thinking": False, **extra}
    resp = httpx.post(
        beijing_openai_base_http_api_url, headers=headers, json=payload, timeout=120
    )
    resp.raise_for_status()
    return resp.json()


def part_a():
    print("\n## Part A: the handshake, step by step\n")
    messages = [{"role": "user", "content": QUESTIONS["weather"]}]

    raw = post_raw(DEMO_MODEL, messages, tools=[WEATHER_TOOL])
    print("Step 1 - raw non-stream response:")
    print(json.dumps(raw, ensure_ascii=False, indent=2))
    raw_calls = raw["choices"][0]["message"]["tool_calls"]

    streamed = []
    content, usage, finish = stream_chat(
        messages,
        DEMO_MODEL,
        tools=[WEATHER_TOOL],
        tool_calls=streamed,
        print_content=False,
    )
    print("\nStep 2 - stream_chat assembled tool_calls:")
    print(json.dumps(streamed, ensure_ascii=False, indent=2))
    print(f"finish_reason={finish}, content={content!r}")
    same = [
        (c["function"]["name"], json.loads(c["function"]["arguments"]))
        for c in streamed
    ] == [
        (c["function"]["name"], json.loads(c["function"]["arguments"]))
        for c in raw_calls
    ]
    print(f"same name + arguments as non-stream: {same}")

    call = streamed[0]
    result = get_weather(**json.loads(call["function"]["arguments"]))
    messages += [
        {"role": "assistant", "content": content, "tool_calls": streamed},
        {
            "role": "tool",
            "tool_call_id": call["id"],
            "content": json.dumps(result, ensure_ascii=False),
        },
    ]
    print(f"\nStep 3 - protocol check: {check_tool_protocol(messages) or 'ok'}")
    print("final answer:")
    answer, usage, finish = stream_chat(
        messages, DEMO_MODEL, tools=[WEATHER_TOOL], print_content=False
    )
    print(f"> {answer}")
    print(f"finish_reason={finish}, usage={usage}")


def honored(mode: str, question: str, names: list[str]) -> bool:
    if mode == "auto":
        return names == EXPECTED_AUTO[question]
    if mode == "none":
        return not names
    if mode == "required":
        return bool(names)
    return bool(names) and set(names) == {"get_stock_price"}


def part_b():
    print("\n## Part B: does each model honor tool_choice?\n")
    models = free_models("text") + [LOCAL_WEAK_MODEL]
    records = []
    for model in models:
        for mode, choice in TOOL_CHOICES.items():
            for qid, question in QUESTIONS.items():
                calls = []
                try:
                    content, _, finish = stream_chat(
                        [{"role": "user", "content": question}],
                        model,
                        url_for(model),
                        tools=[WEATHER_TOOL, STOCK_TOOL],
                        tool_choice=choice,
                        tool_calls=calls,
                        print_content=False,
                    )
                    error = None
                except RuntimeError as e:
                    content, finish, error = "", None, str(e)[:120]
                names = [c["function"]["name"] for c in calls]
                records.append(
                    {
                        "model": model,
                        "mode": mode,
                        "question": qid,
                        "names": names,
                        "arguments": [c["function"]["arguments"] for c in calls],
                        "finish": finish,
                        "has_content": bool(content.strip()),
                        "error": error,
                        "honored": None if error else honored(mode, qid, names),
                    }
                )
                print(".", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)

    print("honored = constraint satisfied; cells show passes out of 3 questions\n")
    print("| model | auto | none | required | named |")
    print("|---|---|---|---|---|")
    for model in models:
        cells = []
        for mode in TOOL_CHOICES:
            rows = [r for r in records if r["model"] == model and r["mode"] == mode]
            errors = sum(r["error"] is not None for r in rows)
            cell = f"{sum(r['honored'] is True for r in rows)}/3"
            cells.append(cell + (f" ({errors} err)" if errors else ""))
        print(f"| {model} | " + " | ".join(cells) + " |")

    print(
        "\nDetails of every non-honored call, plus forced calls on the no-tool question:"
    )
    for r in records:
        forced_no_tool = r["question"] == "no_tool" and r["names"]
        if r["honored"] is False or r["error"] or forced_no_tool:
            print(
                f"- {r['model']} {r['mode']} {r['question']}: names={r['names']} args={r['arguments']} "
                f"finish={r['finish']} content={r['has_content']} err={r['error']}"
            )
    return records


def part_c():
    print(
        "\n## Part C: broken histories - does the API notice? does check_tool_protocol?\n"
    )
    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city": "北京"}'},
    }
    user = {"role": "user", "content": QUESTIONS["weather"]}
    assistant = {"role": "assistant", "content": "", "tool_calls": [call]}
    tool = {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": json.dumps(get_weather("北京"), ensure_ascii=False),
    }
    cases = {
        "valid": [user, assistant, tool],
        "missing tool message": [user, assistant, {"role": "user", "content": "继续"}],
        "wrong tool_call_id": [user, assistant, {**tool, "tool_call_id": "call_999"}],
        "tool after user": [user, assistant, {"role": "user", "content": "快点"}, tool],
    }
    for name, messages in cases.items():
        try:
            answer = post_raw(DEMO_MODEL, messages, tools=[WEATHER_TOOL])["choices"][0][
                "message"
            ]
            api = f"accepted, answer={(answer.get('content') or '')[:50]!r} tool_calls={bool(answer.get('tool_calls'))}"
        except httpx.HTTPStatusError as e:
            api = f"HTTP {e.response.status_code}"
        print(f"- {name}: API {api}")
        print(f"  check_tool_protocol: {check_tool_protocol(messages) or 'ok'}")


if __name__ == "__main__":
    import contextlib
    from datetime import datetime, timezone

    parts = sys.argv[1:] or ["A", "B", "C"]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "01a_message_flow.md"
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
            (RESULTS_DIR / "01a_records.json").write_text(
                json.dumps(records, ensure_ascii=False, indent=1)
            )
        if "C" in parts:
            part_c()
    print(f"Output saved to {out_path}")


"""
=== 检查题(用自己的话回答; 参考答案在 docs/notes.md §1.4) ===

1. "模型调用了 get_weather" 这句话哪里不准确? 函数到底是在哪里、被谁执行的?
2. 第 3 步发回去的 messages 里, 为什么必须带上那条 assistant(tool_calls) 消息? 只发 tool 消息会怎样?
3. 流式拼接为什么按 index 而不是按 id 合并? 如果一次返回了两个调用, 按 id 合并会出什么问题?
4. 用户问"介绍一下你自己", 你用了 tool_choice="required", 结果会怎样? 什么场景下才适合用 required 或指定函数?
5. 百炼不检查 tool_call_id 是否对得上。如果你的代码把两个并行调用的结果对调了, 会发生什么? 怎么防?
"""
