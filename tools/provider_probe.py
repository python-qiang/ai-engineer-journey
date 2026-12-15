"""
provider_probe.py - 同一组能力探测, 在几个 "OpenAI 兼容" 平台上各跑一遍, 看哪些地方真的兼容

用原始 HTTP(httpx)而不是 SDK, 这样能看到平台额外返回的字段(reasoning_content、encrypted_content 等)。
每项探测只花几百 token; 结果缓存在 devenv_temp/test_results/provider_probe/probe.json, 重跑不再花钱。
接入新平台时: 在 framework/providers.py 加一个 Provider, 在 TARGETS 里加上要测的模型, 再跑一遍。

探测项:
  basic        默认参数下的普通对话: usage 字段、有没有 reasoning_content、reasoning_tokens
  thinking_off 按平台文档的写法关思考(百炼 / SCNet: enable_thinking=false; 方舟: thinking.type=disabled)
  json_object  response_format=json_object
  json_schema  response_format=json_schema + strict
  tool_auto    tool_choice 不传, 问天气
  tool_required tool_choice=required, 问一个不需要工具的问题(看会不会编参数)
  tool_none    tool_choice=none, 问天气
  tool_named   tool_choice 指定函数
  no_parallel  parallel_tool_calls=false, 问两个城市
  stream_tools 流式下的 tool_calls 分片: 第一个分片带不带 id / name, 后续分片怎么拼
  round_trip   把工具结果回传, 不回传任何思考字段, 看第二轮能不能正常回答
  bad_protocol 漏掉 tool 消息直接发下一轮(OpenAI 官方接口会 400)

运行: python tools/provider_probe.py            # 跑 TARGETS 里没缓存的
      python tools/provider_probe.py ark/glm-5.4 # 只跑一个
"""

import json
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from framework.providers import split

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "devenv_temp" / "test_results" / "provider_probe"
STORE = OUT_DIR / "probe.json"

# model -> extra body that keeps the probe cheap (lowest thinking the model accepts on that platform)
TARGETS = {
    "kimi-k3.1-pro": {"enable_thinking": False},
    "glm-5.4": {"enable_thinking": True},
    "deepseek-v4.1-flash": {"enable_thinking": False},
    "ark/kimi-k3.1-pro": {"reasoning_effort": "low"},
    "ark/glm-5.4": {"reasoning_effort": "low"},
    "ark/deepseek-v4.1-flash": {"reasoning_effort": "none"},
    "ark/doubao-seed-2.1-pro": {"thinking": {"type": "disabled"}},
    "scnet/SCNet-Max": {"enable_thinking": False},
    "ark/glm-5.2": {"thinking": {"type": "disabled"}},
    "ark/glm-5.3-flash": {"thinking": {"type": "disabled"}},
    "ark/deepseek-v4.1-flash-economy": {"thinking": {"type": "disabled"}},
    "ark/doubao-seed-2.1-turbo": {"thinking": {"type": "disabled"}},
    "ark/doubao-seed-2.0-lite": {"thinking": {"type": "disabled"}},
    "ark/doubao-seed-2.0-mini": {"thinking": {"type": "disabled"}},
    # 2026-12-15: new on Bailian, 1M free tokens (auto-stop on, expires 2027-03-15)
    "deepseek-v4.1-flash-1214": {"enable_thinking": False},
}
THINKING_OFF = {
    "bailian": {"enable_thinking": False},
    "ark": {"thinking": {"type": "disabled"}},
    "scnet": {"enable_thinking": False},
}

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "查询某个城市今天的天气",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "城市名"}},
            "required": ["city"],
        },
    },
}
STOCK = {
    "type": "function",
    "function": {
        "name": "get_stock_price",
        "description": "查询股票的最新价格",
        "parameters": {
            "type": "object",
            "properties": {"symbol": {"type": "string", "description": "股票代码"}},
            "required": ["symbol"],
        },
    },
}
SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "review",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "sentiment": {
                    "type": "string",
                    "enum": ["positive", "negative", "neutral"],
                },
                "score": {"type": "integer"},
            },
            "required": ["sentiment", "score"],
            "additionalProperties": False,
        },
    },
}
REVIEW = "评论: 物流很快, 但是包装破了。"


def user(text):
    return [{"role": "user", "content": text}]


def post(provider, body, stream=False):
    start = time.perf_counter()
    with httpx.Client(timeout=300) as client:
        if not stream:
            r = client.post(
                f"{provider.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {provider.api_key}"},
                json=body,
            )
            try:
                data = r.json()
            except ValueError:
                data = {"raw": r.text[:300]}
            return r.status_code, data, time.perf_counter() - start
        chunks = []
        with client.stream(
            "POST",
            f"{provider.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {provider.api_key}"},
            json={**body, "stream": True, "stream_options": {"include_usage": True}},
        ) as r:
            if r.status_code != 200:
                return (
                    r.status_code,
                    {"raw": r.read().decode()[:300]},
                    time.perf_counter() - start,
                )
            for line in r.iter_lines():
                if line.startswith("data:") and line[5:].strip() != "[DONE]":
                    chunks.append(json.loads(line[5:]))
        return 200, {"chunks": chunks}, time.perf_counter() - start


def message(data):
    return ((data.get("choices") or [{}])[0]).get("message") or {}


def usage(data):
    u = data.get("usage") or {}
    return {
        "prompt": u.get("prompt_tokens"),
        "completion": u.get("completion_tokens"),
        "reasoning": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
    }


def calls(data):
    return [
        (c["function"]["name"], c["function"].get("arguments"))
        for c in (message(data).get("tool_calls") or [])
    ]


def error(status, data):
    if status == 200:
        return None
    err = data.get("error") or data
    return f"HTTP {status}: {str(err.get('message') if isinstance(err, dict) else err)[:160]}"


def parse_json(text):
    try:
        return json.loads(text), None
    except (TypeError, ValueError) as e:
        return None, type(e).__name__


def run_probe(name, provider, model_id, cheap):
    base = {"model": model_id, "max_tokens": 800}
    if name == "basic":
        status, data, secs = post(
            provider, {**base, "messages": user("只回答一个字: 好")}
        )
        msg = message(data)
        return {
            "error": error(status, data),
            "content": (msg.get("content") or "")[:40],
            "extra_message_fields": sorted(
                k for k in msg if k not in ("role", "content")
            ),
            "extra_top_fields": sorted(
                k
                for k in data
                if k not in ("id", "object", "created", "model", "choices", "usage")
            ),
            "returned_model": data.get("model"),
            "usage": usage(data),
            "seconds": round(secs, 1),
        }
    if name == "thinking_off":
        status, data, _ = post(
            provider,
            {
                **base,
                "messages": user("只回答一个字: 好"),
                **THINKING_OFF[provider.name],
            },
        )
        return {
            "error": error(status, data),
            "has_reasoning_content": bool(message(data).get("reasoning_content")),
            "usage": usage(data),
        }
    if name == "json_object":
        status, data, _ = post(
            provider,
            {
                **base,
                **cheap,
                "messages": user(f"用 JSON 返回 sentiment 和 score(1-5)。{REVIEW}"),
                "response_format": {"type": "json_object"},
            },
        )
        content = message(data).get("content") or ""
        parsed, err = parse_json(content)
        return {
            "error": error(status, data),
            "parsed": parsed is not None,
            "parse_error": err,
            "content": content[:120],
        }
    if name == "json_schema":
        status, data, _ = post(
            provider,
            {
                **base,
                **cheap,
                "messages": user(f"分析这条评论的情感并打分(1-5)。{REVIEW}"),
                "response_format": SCHEMA,
            },
        )
        content = message(data).get("content") or ""
        parsed, err = parse_json(content)
        valid = (
            isinstance(parsed, dict)
            and set(parsed) == {"sentiment", "score"}
            and parsed["sentiment"] in ("positive", "negative", "neutral")
            and isinstance(parsed["score"], int)
        )
        return {
            "error": error(status, data),
            "parsed": parsed is not None,
            "schema_valid": valid,
            "content": content[:120],
        }
    tool_cases = {
        "tool_auto": ("北京今天天气怎么样?", {}),
        "tool_required": ("介绍一下你自己。", {"tool_choice": "required"}),
        "tool_none": ("北京今天天气怎么样?", {"tool_choice": "none"}),
        "tool_named": (
            "北京今天天气怎么样?",
            {
                "tool_choice": {
                    "type": "function",
                    "function": {"name": "get_stock_price"},
                }
            },
        ),
        "no_parallel": (
            "北京和上海今天天气分别怎么样?",
            {"parallel_tool_calls": False},
        ),
    }
    if name in tool_cases:
        question, extra = tool_cases[name]
        status, data, _ = post(
            provider,
            {
                **base,
                **cheap,
                "messages": user(question),
                "tools": [WEATHER, STOCK],
                **extra,
            },
        )
        choice = (data.get("choices") or [{}])[0]
        return {
            "error": error(status, data),
            "finish_reason": choice.get("finish_reason"),
            "tool_calls": calls(data),
            "content": (message(data).get("content") or "")[:80],
        }
    if name == "stream_tools":
        status, data, _ = post(
            provider,
            {
                **base,
                **cheap,
                "messages": user("北京今天天气怎么样?"),
                "tools": [WEATHER],
            },
            stream=True,
        )
        if status != 200:
            return {"error": error(status, data)}
        pieces = [
            tc
            for chunk in data["chunks"]
            for choice in chunk.get("choices") or []
            for tc in (choice.get("delta") or {}).get("tool_calls") or []
        ]
        first = pieces[0] if pieces else {}
        joined = "".join(
            (p.get("function") or {}).get("arguments") or "" for p in pieces
        )
        return {
            "error": None,
            "tool_call_chunks": len(pieces),
            "first_chunk_has_id": bool(first.get("id")),
            "first_chunk_has_name": bool((first.get("function") or {}).get("name")),
            "later_chunks_have_id": any(p.get("id") for p in pieces[1:]),
            "all_have_index": all("index" in p for p in pieces),
            "joined_arguments": joined[:80],
            "usage_in_last_chunk": bool(
                data["chunks"] and data["chunks"][-1].get("usage")
            ),
        }
    if name in ("round_trip", "bad_protocol"):
        first_status, first, _ = post(
            provider,
            {
                **base,
                **cheap,
                "messages": user("北京今天天气怎么样?"),
                "tools": [WEATHER],
            },
        )
        msg = message(first)
        tcs = msg.get("tool_calls") or []
        if first_status != 200 or not tcs:
            return {
                "error": error(first_status, first) or "first turn made no tool call"
            }
        assistant = {
            "role": "assistant",
            "content": msg.get("content") or "",
            "tool_calls": tcs,
        }
        history = user("北京今天天气怎么样?") + [assistant]
        if name == "round_trip":
            history += [
                {"role": "tool", "tool_call_id": tc["id"], "content": "晴, 25 度"}
                for tc in tcs
            ]
        else:
            history += user("那上海呢?")
        status, data, _ = post(
            provider, {**base, **cheap, "messages": history, "tools": [WEATHER]}
        )
        return {
            "error": error(status, data),
            "first_turn_extra_fields": sorted(
                k for k in msg if k not in ("role", "content", "tool_calls")
            ),
            "answer": (message(data).get("content") or "")[:80],
            "tool_calls": calls(data),
        }
    raise ValueError(name)


def round_trip_thinking(provider, model_id):
    """Thinking ON: does the second turn work without passing encrypted_content back, and with it?"""
    base = {"model": model_id, "max_tokens": 2000}
    first_status, first, _ = post(
        provider, {**base, "messages": user("北京今天天气怎么样?"), "tools": [WEATHER]}
    )
    msg = message(first)
    tcs = msg.get("tool_calls") or []
    if first_status != 200 or not tcs:
        return {"error": error(first_status, first) or "first turn made no tool call"}
    result = {
        "first_turn_extra_fields": sorted(
            k for k in msg if k not in ("role", "content", "tool_calls")
        )
    }
    for label, keep in [
        ("without_passback", ()),
        ("with_passback", ("reasoning_content", "encrypted_content")),
    ]:
        assistant = {
            "role": "assistant",
            "content": msg.get("content") or "",
            "tool_calls": tcs,
        }
        assistant.update({k: msg[k] for k in keep if k in msg})
        history = user("北京今天天气怎么样?") + [assistant]
        history += [
            {"role": "tool", "tool_call_id": tc["id"], "content": "晴, 25 度"}
            for tc in tcs
        ]
        status, data, _ = post(
            provider, {**base, "messages": history, "tools": [WEATHER]}
        )
        result[label] = {
            "error": error(status, data),
            "answer": (message(data).get("content") or "")[:60],
            "prompt_tokens": usage(data)["prompt"],
        }
    return result


THINKING_ROUND_TRIP = ["ark/doubao-seed-2.1-pro"]
TOOL_AUTO_REPEATS = 3


PROBES = [
    "basic",
    "thinking_off",
    "json_object",
    "json_schema",
    "tool_auto",
    "tool_required",
    "tool_none",
    "tool_named",
    "no_parallel",
    "stream_tools",
    "round_trip",
    "bad_protocol",
]


def probes_for(model):
    extra = [f"tool_auto_r{n}" for n in range(TOOL_AUTO_REPEATS)]
    if model in THINKING_ROUND_TRIP:
        extra.append("round_trip_thinking")
    return PROBES + extra


def run_any(probe, provider, model_id, cheap):
    if probe == "round_trip_thinking":
        return round_trip_thinking(provider, model_id)
    if probe.startswith("tool_auto_r"):
        return run_probe("tool_auto", provider, model_id, cheap)
    return run_probe(probe, provider, model_id, cheap)


def main(only=None):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    store = json.loads(STORE.read_text(encoding="utf-8")) if STORE.exists() else {}
    targets = {only: TARGETS[only]} if only else TARGETS
    for model, cheap in targets.items():
        provider, model_id = split(model)
        for probe in probes_for(model):
            key = f"{model}|{probe}"
            if key in store:
                continue
            try:
                result = run_any(probe, provider, model_id, cheap)
            except httpx.HTTPError as e:
                result = {"error": f"{type(e).__name__}: {e}"[:160]}
            result.update(model=model_id, provider=provider.name)
            store[key] = result
            STORE.write_text(
                json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8"
            )
            print(
                f"{model:<26} {probe:<14} {json.dumps({k: v for k, v in result.items() if k not in ('model', 'provider')}, ensure_ascii=False)[:230]}"
            )


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
