"""
framework/tools.py - Function Calling helpers shared from week 4 on.

check_tool_protocol: the Bailian API does not reject a missing tool message or a wrong tool_call_id
(week 4 probe), so the caller has to keep the message history valid itself.
tool_schema: Pydantic argument model -> one entry of the `tools` request parameter (02a).
ToolRegistry: name -> (schema, argument model, function); dispatch() turns tool_calls into tool messages (03a).

Failures are handled by kind instead of "retry everything":
    invalid_arguments  bad JSON / Pydantic error  -> returned to the model so it can fix the arguments
    unknown_tool       name not registered        -> returned to the model
    business_error     tool raised BusinessError  -> returned to the model, never retried (retrying will not help)
    transient_error    tool raised TransientError -> retried with backoff, but only for tools without side effects
    status_unknown     TransientError on a side-effect tool -> not retried: the first call may already have happened
    internal_error     any other exception        -> returned to the model, not retried
"""

import hashlib
import json
import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from pydantic import BaseModel

from framework.structured import validation_errors

logger = logging.getLogger(__name__)


class BusinessError(Exception):
    """A definite business failure (not found, permission denied). Retrying gives the same answer."""


class TransientError(Exception):
    """A temporary failure (timeout, rate limit). Retrying may succeed."""


def _strip_titles(node):
    if isinstance(node, dict):
        node.pop("title", None)
        for key, value in node.items():
            if key == "properties":
                for prop in value.values():
                    _strip_titles(prop)
            else:
                _strip_titles(value)
    elif isinstance(node, list):
        for item in node:
            _strip_titles(item)
    return node


def tool_schema(name: str, description: str, args_model: type[BaseModel]) -> dict:
    """Pydantic adds a "title" to every node; it only costs tokens, so it is dropped (property names are kept)."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": _strip_titles(args_model.model_json_schema()),
        },
    }


def check_tool_protocol(messages: list[dict]) -> list[str]:
    """Return the protocol problems in a messages array (empty list = valid).

    Rule: every assistant message with tool_calls is followed directly by one tool message per tool_call_id,
    before any other message; tool messages may only answer the tool calls just above them.
    """
    problems = []
    pending: set[str] = set()
    for i, message in enumerate(messages):
        role = message.get("role")
        if role == "tool":
            call_id = message.get("tool_call_id")
            if call_id in pending:
                pending.discard(call_id)
            else:
                problems.append(
                    f"messages[{i}]: tool message answers unknown or already answered id {call_id!r}"
                )
            continue
        if pending:
            problems.append(
                f"messages[{i}]: {role} message before tool results for {sorted(pending)}"
            )
            pending = set()
        if role == "assistant" and message.get("tool_calls"):
            ids = [call.get("id") for call in message["tool_calls"]]
            if len(set(ids)) != len(ids) or not all(ids):
                problems.append(
                    f"messages[{i}]: tool_calls ids are empty or duplicated: {ids}"
                )
            pending = set(ids)
    if pending:
        problems.append(f"end of messages: no tool results for {sorted(pending)}")
    return problems


@dataclass
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    func: Callable
    side_effect: bool = False


@dataclass
class ToolResult:
    call_id: str
    name: str
    ok: bool
    payload: dict
    attempts: int = 0
    latency: float = 0.0

    @property
    def message(self) -> dict:
        return {
            "role": "tool",
            "tool_call_id": self.call_id,
            "content": json.dumps(self.payload, ensure_ascii=False),
        }


def idempotency_key(name: str, args: dict) -> str:
    """Same tool + same arguments -> same key, so a repeated identical side-effect call can be detected downstream."""
    canonical = json.dumps(args, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(f"{name}:{canonical}".encode()).hexdigest()[:16]


@dataclass
class ToolRegistry:
    max_retries: int = 2
    backoff: float = 0.5
    max_result_chars: int = 4000
    tools: dict[str, Tool] = field(default_factory=dict)

    def register(
        self,
        name: str,
        description: str,
        args_model: type[BaseModel],
        side_effect: bool = False,
    ):
        """Decorator. The function receives the validated arguments as keyword arguments;
        side-effect tools also receive idempotency_key=..."""

        def decorator(func):
            self.tools[name] = Tool(name, description, args_model, func, side_effect)
            return func

        return decorator

    def schemas(self) -> list[dict]:
        return [
            tool_schema(t.name, t.description, t.args_model)
            for t in self.tools.values()
        ]

    def _error(self, call_id, name, error_type, message, attempts=0, **extra):
        return ToolResult(
            call_id,
            name,
            False,
            {"ok": False, "error_type": error_type, "message": message, **extra},
            attempts,
        )

    def execute(self, call: dict) -> ToolResult:
        call_id, name = call["id"], call["function"]["name"]
        raw = call["function"].get("arguments") or "{}"
        tool = self.tools.get(name)
        if tool is None:
            return self._error(
                call_id,
                name,
                "unknown_tool",
                f"no tool named {name!r}; available: {list(self.tools)}",
            )
        errors = validation_errors(raw, tool.args_model)
        if errors:
            return self._error(
                call_id,
                name,
                "invalid_arguments",
                "arguments failed validation, fix them and call again",
                errors=[
                    {"field": ".".join(map(str, e["loc"])), "problem": e["msg"]}
                    for e in errors
                ],
            )
        args = tool.args_model.model_validate_json(raw).model_dump()
        kwargs = (
            {**args, "idempotency_key": idempotency_key(name, args)}
            if tool.side_effect
            else args
        )

        attempts = 0
        while True:
            attempts += 1
            try:
                result = tool.func(**kwargs)
                break
            except BusinessError as e:
                return self._error(call_id, name, "business_error", str(e), attempts)
            except TransientError as e:
                if tool.side_effect:
                    return self._error(
                        call_id,
                        name,
                        "status_unknown",
                        f"{e}; the action may or may not have happened, do not repeat it automatically, "
                        "tell the user and let them check",
                        attempts,
                    )
                if attempts > self.max_retries:
                    return self._error(
                        call_id,
                        name,
                        "transient_error",
                        f"{e}; still failing after {attempts} attempts",
                        attempts,
                    )
                logger.warning(
                    "tool %s transient error (attempt %d): %s", name, attempts, e
                )
                time.sleep(self.backoff * 2 ** (attempts - 1))
            except Exception as e:
                logger.exception("tool %s crashed", name)
                return self._error(
                    call_id,
                    name,
                    "internal_error",
                    f"{type(e).__name__}: {e}",
                    attempts,
                )

        text = json.dumps(result, ensure_ascii=False)
        if len(text) > self.max_result_chars:
            payload = {
                "ok": True,
                "truncated": True,
                "result": text[: self.max_result_chars],
            }
        else:
            payload = {"ok": True, "result": result}
        return ToolResult(call_id, name, True, payload, attempts)

    def _timed(self, call):
        start = time.perf_counter()
        result = self.execute(call)
        result.latency = time.perf_counter() - start
        return result

    def dispatch(
        self, tool_calls: list[dict], parallel: bool = True
    ) -> list[ToolResult]:
        """Execute every call; results come back in the same order as tool_calls, each tied to its call id."""
        if not parallel or len(tool_calls) < 2:
            return [self._timed(c) for c in tool_calls]
        with ThreadPoolExecutor(max_workers=len(tool_calls)) as pool:
            return list(pool.map(self._timed, tool_calls))
