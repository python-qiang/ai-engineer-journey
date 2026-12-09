"""
framework/tools.py - Function Calling helpers shared from week 4 on.

check_tool_protocol: the Bailian API does not reject a missing tool message or a wrong tool_call_id
(week 4 probe), so the caller has to keep the message history valid itself.
tool_schema: Pydantic argument model -> one entry of the `tools` request parameter (02a).
"""

from pydantic import BaseModel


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
        "function": {"name": name, "description": description,
                     "parameters": _strip_titles(args_model.model_json_schema())},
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
                problems.append(f"messages[{i}]: tool message answers unknown or already answered id {call_id!r}")
            continue
        if pending:
            problems.append(f"messages[{i}]: {role} message before tool results for {sorted(pending)}")
            pending = set()
        if role == "assistant" and message.get("tool_calls"):
            ids = [call.get("id") for call in message["tool_calls"]]
            if len(set(ids)) != len(ids) or not all(ids):
                problems.append(f"messages[{i}]: tool_calls ids are empty or duplicated: {ids}")
            pending = set(ids)
    if pending:
        problems.append(f"end of messages: no tool results for {sorted(pending)}")
    return problems
