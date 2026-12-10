"""
framework/chat.py - 统一的流式对话函数

所有练习文件复用此函数, 不再各自重写流式逻辑.
"""

import json
import logging
import os
import time

import httpx

from framework.consts import DEFAULT_MODEL, beijing_openai_base_http_api_url

logger = logging.getLogger(__name__)

API_KEY = os.environ.get("BEIJING_API_KEY")
if not API_KEY:
    raise RuntimeError("BEIJING_API_KEY 未设置, 请确认 direnv 已加载")


def stream_chat(
    messages: list[dict],
    model: str = DEFAULT_MODEL,
    url: str = beijing_openai_base_http_api_url,
    max_tokens: int | None = None,
    enable_thinking: bool = False,
    show_thinking: bool = False,
    print_content: bool = True,
    timing: dict | None = None,
    response_format: dict | None = None,
    tools: list[dict] | None = None,
    tool_choice: str | dict | None = None,
    parallel_tool_calls: bool | None = None,
    tool_calls: list | None = None,
    extra_body: dict | None = None,
) -> dict:
    """流式调用大模型 API.

    Args:
        messages: 完整的 messages 数组 (调用方自己构造)
        model: 模型名称
        url: API 地址 (云端或本地 Ollama)
        max_tokens: 最大输出 token 数 (None=不限制)
        enable_thinking: 是否开启思考模式
        show_thinking: 是否打印思考过程
        print_content: 是否打印回复内容到终端
        timing: if a dict is given, "ttft" (seconds until the first reasoning or content token) is written into it
        response_format: passed through as-is, e.g. {"type": "json_object"} or {"type": "json_schema", ...}
        tools / tool_choice / parallel_tool_calls: passed through as-is (OpenAI function calling format)
        tool_calls: if a list is given, the tool calls assembled from the stream are appended to it, each as
            {"id", "type": "function", "function": {"name", "arguments"}} - ready to put into an assistant message
        extra_body: merged into the request body last, for vendor fields such as
            {"reasoning_effort": "low"} or {"thinking_budget": 64}

    Returns:
        (content, usage, finish_reason) tuple:
            content: str - full response text
            usage: dict | None - token statistics
            finish_reason: str | None - stop/length/tool_calls

    model="auto" picks the first free-quota text model (framework/free_models.py) and moves on to the next one
    when a model is out of free quota (HTTP 403) or rejects the request (HTTP 400).
    """
    if model == "auto":
        from framework.free_models import free_models

        last_error = None
        for candidate in free_models("text"):
            try:
                return stream_chat(
                    messages,
                    candidate,
                    url,
                    max_tokens,
                    enable_thinking,
                    show_thinking,
                    print_content,
                    timing,
                    response_format,
                    tools,
                    tool_choice,
                    parallel_tool_calls,
                    tool_calls,
                    extra_body,
                )
            except RuntimeError as e:
                if not str(e).startswith(("HTTP 403", "HTTP 400")):
                    raise
                logger.warning("free model %s unavailable: %s", candidate, str(e)[:80])
                last_error = e
        raise RuntimeError(f"no free text model available: {last_error}")

    headers = {"Content-Type": "application/json"}
    # Local Ollama needs no auth; any remote (cloud) endpoint needs the API key.
    is_local = "localhost" in url or "127.0.0.1" in url
    if not is_local:
        headers["Authorization"] = f"Bearer {API_KEY}"

    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    # Ollama's OpenAI-compatible API ignores enable_thinking and max_completion_tokens (docs + 2026-12 probe);
    # it reads reasoning_effort ("none" = think off) and max_tokens instead.
    if is_local:
        if not enable_thinking:
            payload["reasoning_effort"] = "none"
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
    else:
        payload["enable_thinking"] = enable_thinking
        if max_tokens is not None:
            payload["max_completion_tokens"] = max_tokens
    if response_format is not None:
        payload["response_format"] = response_format
    if tools is not None:
        payload["tools"] = tools
    if tool_choice is not None:
        payload["tool_choice"] = tool_choice
    if parallel_tool_calls is not None:
        payload["parallel_tool_calls"] = parallel_tool_calls
    if extra_body:
        payload.update(extra_body)

    partial_calls: dict[int, dict] = {}
    full_content = ""
    reasoning_content = ""
    reasoning_done = False
    usage_info = None
    finish_reason = None

    logger.debug(
        "stream_chat: model=%s, messages=%d, url=%s", model, len(messages), url[:40]
    )

    start_time = time.perf_counter()
    with httpx.stream(
        "POST",
        url,
        headers=headers,
        json=payload,
        timeout=httpx.Timeout(120.0, connect=10.0),
    ) as resp:
        if resp.status_code != 200:
            error = resp.read().decode()
            logger.error("API error: HTTP %d - %s", resp.status_code, error[:100])
            raise RuntimeError(f"HTTP {resp.status_code}: {error[:200]}")

        for line in resp.iter_lines():
            if not line.startswith("data: "):
                continue

            data_str = line[6:]

            if data_str == "[DONE]":
                break

            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            # usage chunk: choices 为空且 usage 有值
            if not chunk.get("choices") and chunk.get("usage"):
                usage_info = chunk["usage"]
                continue

            choices = chunk.get("choices", [])
            if not choices:
                continue

            choice = choices[0]
            delta = choice.get("delta", {})

            if (
                timing is not None
                and "ttft" not in timing
                and (
                    delta.get("reasoning_content")
                    or delta.get("reasoning")
                    or delta.get("content")
                )
            ):
                timing["ttft"] = time.perf_counter() - start_time

            # Reasoning: Bailian sends "reasoning_content", Ollama's OpenAI-compatible API sends "reasoning".
            reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if reasoning:
                reasoning_content += reasoning
                if show_thinking and print_content:
                    print(reasoning, end="", flush=True)

            # 正文内容
            content = delta.get("content", "")
            if content:
                if (
                    not reasoning_done
                    and reasoning_content
                    and show_thinking
                    and print_content
                ):
                    print("\n--- 思考完毕 ---\n")
                    reasoning_done = True
                full_content += content
                if print_content:
                    print(content, end="", flush=True)

            # Cloud models send id/name in the first fragment and only argument pieces afterwards, so merge by index.
            for fragment in delta.get("tool_calls") or []:
                call = partial_calls.setdefault(
                    fragment.get("index", 0),
                    {
                        "id": "",
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    },
                )
                if fragment.get("id"):
                    call["id"] = fragment["id"]
                function = fragment.get("function") or {}
                if function.get("name"):
                    call["function"]["name"] = function["name"]
                call["function"]["arguments"] += function.get("arguments") or ""

            # finish_reason
            if choice.get("finish_reason"):
                finish_reason = choice["finish_reason"]

    if print_content:
        print()  # 换行

    if tool_calls is not None:
        tool_calls.extend(partial_calls[i] for i in sorted(partial_calls))

    return full_content, usage_info, finish_reason
