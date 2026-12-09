"""
framework/structured.py - Structured output helpers (Week 3).

to_strict_json_schema(model): Pydantic model -> JSON Schema in the shape strict structured-output APIs expect
(every property required, additionalProperties false on every object).
"""

import copy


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
        "json_schema": {"name": name or model.__name__, "strict": True, "schema": to_strict_json_schema(model)},
    }
