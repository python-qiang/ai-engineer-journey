"""
framework/agent.py - The minimal agent loop (week 4, 04a): call the model -> run its tool calls -> repeat.

run_agent stops when the model answers without tool calls, or after max_iterations model calls.
On the limit it either returns a fixed message, or (finalize=True) makes one more call without tools
so the model has to summarise what it has so far.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from framework.chat import stream_chat
from framework.consts import beijing_openai_base_http_api_url
from framework.tools import ToolRegistry, ToolResult, check_tool_protocol

LIMIT_MESSAGE = "已达到最大步数, 任务没有完成。"
FINALIZE_PROMPT = "已达到工具调用次数上限, 不能再调用工具。请根据目前已经拿到的信息回答用户; 没有完成的部分请如实说明。"


@dataclass
class Step:
    iteration: int
    tool_calls: list[dict]
    results: list[ToolResult]
    content: str
    prompt_tokens: int
    completion_tokens: int
    latency: float


@dataclass
class AgentResult:
    answer: str
    stop_reason: str  # "final" | "max_iterations"
    messages: list[dict]
    steps: list[Step] = field(default_factory=list)

    @property
    def prompt_tokens(self):
        return sum(s.prompt_tokens for s in self.steps)

    @property
    def completion_tokens(self):
        return sum(s.completion_tokens for s in self.steps)

    @property
    def tool_calls(self):
        return [c for s in self.steps for c in s.tool_calls]


def _call(messages, model, url, tools, print_content):
    calls = []
    start = time.perf_counter()
    content, usage, _ = stream_chat(
        messages, model, url, print_content=print_content, tools=tools, tool_calls=calls
    )
    usage = usage or {}
    return (
        content,
        calls,
        usage.get("prompt_tokens") or 0,
        usage.get("completion_tokens") or 0,
        time.perf_counter() - start,
    )


def run_agent(
    messages: list[dict],
    registry: ToolRegistry,
    *,
    model: str,
    url: str = beijing_openai_base_http_api_url,
    max_iterations: int = 5,
    finalize: bool = False,
    parallel: bool = True,
    print_content: bool = False,
    on_step: Callable[[Step, "AgentResult"], None] | None = None,
) -> AgentResult:
    """messages is copied, not modified. Every model call counts as one iteration (including the final answer)."""
    history = list(messages)
    result = AgentResult("", "max_iterations", history)
    for iteration in range(1, max_iterations + 1):
        problems = check_tool_protocol(history)
        if problems:
            raise RuntimeError(
                f"broken tool protocol before iteration {iteration}: {problems}"
            )
        content, calls, p_tok, c_tok, latency = _call(
            history, model, url, registry.schemas(), print_content
        )
        if not calls:
            history.append({"role": "assistant", "content": content})
            step = Step(iteration, [], [], content, p_tok, c_tok, latency)
            result.steps.append(step)
            result.answer, result.stop_reason = content, "final"
            if on_step:
                on_step(step, result)
            return result
        history.append({"role": "assistant", "content": content, "tool_calls": calls})
        tool_results = registry.dispatch(calls, parallel=parallel)
        history.extend(r.message for r in tool_results)
        step = Step(iteration, calls, tool_results, content, p_tok, c_tok, latency)
        result.steps.append(step)
        if on_step:
            on_step(step, result)

    if finalize:
        history.append({"role": "user", "content": FINALIZE_PROMPT})
        content, _, p_tok, c_tok, latency = _call(
            history, model, url, None, print_content
        )
        history.append({"role": "assistant", "content": content})
        step = Step(max_iterations + 1, [], [], content, p_tok, c_tok, latency)
        result.steps.append(step)
        result.answer = content
        if on_step:
            on_step(step, result)
    else:
        result.answer = LIMIT_MESSAGE
    return result


def print_step(step: Step, result: AgentResult):
    """A ready-made on_step callback: one line per tool call plus the running token total."""
    total = result.prompt_tokens + result.completion_tokens
    if not step.tool_calls:
        print(
            f"[step {step.iteration}] answer ({step.latency:.1f}s, total tokens {total})"
        )
        return
    for call, res in zip(step.tool_calls, step.results, strict=True):
        status = "ok" if res.ok else res.payload.get("error_type")
        print(
            f"[step {step.iteration}] {call['function']['name']}({call['function']['arguments']}) -> {status}"
        )
    print(
        f"[step {step.iteration}] model {step.latency:.1f}s, prompt {step.prompt_tokens} + out "
        f"{step.completion_tokens} tokens, total so far {total}"
    )
