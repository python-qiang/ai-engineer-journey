"""Fault tolerance around tools and models (week 15 15f).

    resilient_tools(tools, ...)   per tool: timeout, retry only transient errors with backoff, circuit breaker;
                                  a final failure goes back to the model as an error result instead of crashing the run
    CircuitBreaker                closed -> open after N consecutive failures -> half-open after a cooldown (one trial call)
    FallbackChat(primary, [..])   bind_tools / invoke with model fallback on transient errors only
    inject_tool_faults / FlakyChat   deterministic fault injection for experiments

Business errors and validation errors are not caught here: react_graph's run_tool already turns them into
error ToolMessages (week 4 classification), and retrying them would not help.
"""

import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout

from langchain_core.exceptions import ModelConnectionError, ModelRateLimitError
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.tools import StructuredTool


class TransientToolError(ConnectionError):
    """A tool's backend is unreachable or overloaded: worth retrying."""


class CircuitBreaker:
    def __init__(
        self, threshold: int = 3, cooldown: float = 60.0, clock=time.monotonic
    ):
        self.threshold, self.cooldown, self.clock = threshold, cooldown, clock
        self.failures = 0
        self.opened_at: float | None = None
        self.trips = 0

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        return "half_open" if self.clock() - self.opened_at >= self.cooldown else "open"

    def allow(self) -> bool:
        return self.state != "open"

    def record(self, ok: bool) -> None:
        if ok:
            self.failures, self.opened_at = 0, None
            return
        self.failures += 1
        if self.state == "half_open" or self.failures >= self.threshold:
            if self.opened_at is None or self.state == "half_open":
                self.trips += 1
            self.opened_at = self.clock()


def _error(error_type: str, message: str, **extra) -> str:
    return json.dumps(
        {"ok": False, "error_type": error_type, "message": message, **extra},
        ensure_ascii=False,
    )


def resilient_tools(
    tools: list,
    *,
    retries: int = 0,
    backoff: float = 0.5,
    timeout: float | None = None,
    breaker_threshold: int | None = None,
    cooldown: float = 60.0,
    is_transient: Callable[[Exception], bool] = lambda e: isinstance(
        e, TransientToolError | TimeoutError | ConnectionError
    ),
    log: list | None = None,
) -> list:
    """Each tool gets its own breaker. Timeouts are not retried (a slow backend usually stays slow)."""
    pool = ThreadPoolExecutor(max_workers=8)

    def wrap(tool):
        breaker = (
            CircuitBreaker(breaker_threshold, cooldown) if breaker_threshold else None
        )

        def call(kwargs):
            if timeout is None:
                return tool.invoke(kwargs)
            future = pool.submit(tool.invoke, kwargs)
            try:
                return future.result(timeout=timeout)
            except FutureTimeout:
                # the worker thread keeps running; Python cannot kill it. The caller just stops waiting
                raise TimeoutError(
                    f"{tool.name} did not answer within {timeout} s"
                ) from None

        def run(**kwargs):
            if breaker and not breaker.allow():
                if log is not None:
                    log.append({"tool": tool.name, "event": "short_circuit"})
                return _error(
                    "tool_unavailable",
                    f"{tool.name} 暂时不可用(连续失败, 已熔断), 请不要再调用它, 用其他工具或已有信息完成任务",
                    retryable=False,
                )
            attempt = 0
            while True:
                try:
                    out = call(kwargs)
                    if breaker:
                        breaker.record(True)
                    if log is not None:
                        log.append(
                            {"tool": tool.name, "event": "ok", "attempt": attempt}
                        )
                    return out
                except TimeoutError as e:
                    final, kind = e, "timeout"
                    break
                except Exception as e:
                    if not is_transient(e):
                        raise
                    final, kind = e, "transient"
                    if attempt >= retries:
                        break
                    attempt += 1
                    if log is not None:
                        log.append(
                            {"tool": tool.name, "event": "retry", "attempt": attempt}
                        )
                    time.sleep(backoff * 2 ** (attempt - 1))
            if breaker:
                breaker.record(False)
            if log is not None:
                log.append({"tool": tool.name, "event": kind, "attempt": attempt})
            return _error(
                "tool_timeout" if kind == "timeout" else "tool_unavailable",
                f"{tool.name} 调用失败({type(final).__name__}: {final}), 已重试 {attempt} 次",
                retryable=False,
            )

        return StructuredTool.from_function(
            func=run,
            name=tool.name,
            description=tool.description,
            args_schema=tool.args_schema,
        )

    return [wrap(t) for t in tools]


def inject_tool_faults(
    tools: list, plan: Callable[[str, int], str | None], slow_seconds: float = 30
) -> list:
    """plan(tool_name, n) for the n-th call of that tool (from 0): None / "error" / "slow"."""
    counts: dict[str, int] = {}

    def wrap(tool):
        def run(**kwargs):
            n = counts.get(tool.name, 0)
            counts[tool.name] = n + 1
            fault = plan(tool.name, n)
            if fault == "error":
                raise TransientToolError(f"{tool.name} backend unreachable (injected)")
            if fault == "slow":
                time.sleep(slow_seconds)
            return tool.invoke(kwargs)

        return StructuredTool.from_function(
            func=run,
            name=tool.name,
            description=tool.description,
            args_schema=tool.args_schema,
        )

    return [wrap(t) for t in tools]


class FlakyChat:
    """A chat model whose n-th call raises ModelConnectionError when plan(n) is true (n counts every call)."""

    def __init__(self, inner, plan: Callable[[int], bool]):
        self.inner, self.plan, self.calls, self.injected = inner, plan, 0, 0

    def _gate(self, runnable):
        def call(value, config=None):
            n = self.calls
            self.calls += 1
            if self.plan(n):
                self.injected += 1
                raise ModelConnectionError("model endpoint unreachable (injected)")
            return runnable.invoke(value, config)

        return RunnableLambda(call)

    def bind_tools(self, tools, **kwargs):
        return self._gate(self.inner.bind_tools(tools, **kwargs))

    def invoke(self, value, config=None, **kwargs):
        return self._gate(self.inner).invoke(value, config)


class FallbackChat:
    """primary.bind_tools(...) with fallbacks to the same tools on other models, for connection errors and 429s only
    (week 9: with_fallbacks catches every exception by default, including 4xx and bugs). Unlike a retry, falling back
    on a quota-exhausted 429 is what we want: the other model has its own quota."""

    def __init__(self, primary, fallbacks: list):
        self.primary, self.fallbacks = primary, fallbacks

    def _chain(self, runnables):
        first, *rest = runnables
        return (
            first.with_fallbacks(
                rest, exceptions_to_handle=(ModelConnectionError, ModelRateLimitError)
            )
            if rest
            else first
        )

    def bind_tools(self, tools, **kwargs):
        return self._chain(
            [m.bind_tools(tools, **kwargs) for m in [self.primary, *self.fallbacks]]
        )

    def invoke(self, value, config=None, **kwargs):
        runnables = [
            m if isinstance(m, Runnable) else RunnableLambda(m.invoke)
            for m in [self.primary, *self.fallbacks]
        ]
        return self._chain(runnables).invoke(value, config)
