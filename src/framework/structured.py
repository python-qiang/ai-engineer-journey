"""
framework/structured.py - Structured output helpers (Week 3).

to_strict_json_schema(model): Pydantic model -> JSON Schema in the shape strict structured-output APIs expect
(every property required, additionalProperties false on every object).
extract(text, model_class, model=...): one json_schema call, validated with Pydantic (04a).
extract_with_retry(messages, model_class, model=...): validate -> feed errors back -> retry, with a fallback (05a).
"""

import copy
import logging
from dataclasses import dataclass, field

from pydantic import BaseModel, ValidationError

from framework.chat import stream_chat
from framework.consts import beijing_openai_base_http_api_url

logger = logging.getLogger(__name__)


def _make_strict(node):
    if isinstance(node, dict):
        if node.get("type") == "object" and "properties" in node:
            node["required"] = list(node["properties"])
            node["additionalProperties"] = False
            for prop in node["properties"].values():
                prop.pop("default", None)
        for value in node.values():
            _make_strict(value)
    elif isinstance(node, list):
        for item in node:
            _make_strict(item)
    return node


def to_strict_json_schema(model):
    """Optional fields stay nullable (anyOf [..., null]) but become required: the model must write null explicitly."""
    return _make_strict(copy.deepcopy(model.model_json_schema()))


def json_schema_format(model, name=None):
    """response_format payload for a json_schema request."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": name or model.__name__,
            "strict": True,
            "schema": to_strict_json_schema(model),
        },
    }


@dataclass
class Extraction:
    value: BaseModel | None
    raw: str | None
    errors: list[dict] = field(default_factory=list)
    usage: dict | None = None


EXTRACT_SYSTEM = "从用户给出的文本中提取信息, 只输出符合给定 JSON schema 的 JSON 对象。文本里没有的信息填 null, 不要编造。"


def validation_errors(raw, model_class):
    """[] if raw parses into model_class, else Pydantic-style error dicts (a JSON syntax error is one dict)."""
    try:
        model_class.model_validate_json(raw)
        return []
    except ValidationError as e:
        return [
            {"loc": err["loc"], "type": err["type"], "msg": err["msg"]}
            for err in e.errors()
        ]


def extract(
    text,
    model_class,
    *,
    model,
    url=beijing_openai_base_http_api_url,
    system=EXTRACT_SYSTEM,
):
    """One json_schema call + Pydantic validation. API errors propagate; validation errors are returned."""
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": text},
    ]
    raw, usage, _ = stream_chat(
        messages,
        model=model,
        url=url,
        print_content=False,
        response_format=json_schema_format(model_class),
    )
    errors = validation_errors(raw, model_class)
    value = None if errors else model_class.model_validate_json(raw)
    return Extraction(value, raw, errors, usage)


@dataclass
class RetryResult:
    value: BaseModel | None
    attempts: list[Extraction]

    @property
    def passed(self):
        return self.value is not None


def feedback_message(errors):
    lines = [
        f"- {'.'.join(map(str, e['loc'])) or '<root>'}: {e['msg']}" for e in errors
    ]
    return (
        "你上一次的输出没有通过 JSON 校验:\n"
        + "\n".join(lines)
        + "\n请修正这些问题, 只输出修正后的完整 JSON 对象。"
    )


def extract_with_retry(
    messages,
    model_class,
    *,
    model,
    url=beijing_openai_base_http_api_url,
    response_format=None,
    max_attempts=3,
    feedback=True,
    fallback=None,
):
    """Call -> validate -> (feed the errors back and call again) up to max_attempts times.

    feedback=False re-sends the original messages instead (a control: plain resampling).
    Returns RetryResult; value is the validated object, or `fallback` after the last failed attempt.
    API errors propagate.
    """
    attempts = []
    conversation = list(messages)
    for _ in range(max_attempts):
        raw, usage, _ = stream_chat(
            conversation,
            model=model,
            url=url,
            print_content=False,
            response_format=response_format,
        )
        errors = validation_errors(raw, model_class)
        attempt = Extraction(
            None if errors else model_class.model_validate_json(raw), raw, errors, usage
        )
        attempts.append(attempt)
        if not errors:
            return RetryResult(attempt.value, attempts)
        if feedback:
            conversation = [
                *conversation,
                {"role": "assistant", "content": raw},
                {"role": "user", "content": feedback_message(errors)},
            ]
    logger.warning(
        "extract_with_retry: %s failed %d attempts, last errors: %s",
        model_class.__name__,
        max_attempts,
        attempts[-1].errors[:3],
    )
    return RetryResult(fallback, attempts)
