"""04c's review dataset and prompts plus a Pydantic-based evaluator, shared by Week 3 (03a-05a)."""

import importlib.util
import json
from pathlib import Path

from pydantic import ValidationError
from review_models import ReviewAnalysis

_path = (
    Path(__file__).resolve().parents[1]
    / "week02_prompt"
    / "04c_prompt_json_constraints.py"
)
_spec = importlib.util.spec_from_file_location("task04c", _path)
task04c = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(task04c)

DATASET = [
    {"review": review, "gt": gt, "category": category}
    for review, gt, category in task04c.DATASET
]
CATEGORIES = task04c.CATEGORIES


def evaluate(content, item):
    """Layered verdict on one raw reply.

    json_syntax: json.loads succeeds on the raw text (any JSON value)
    json_object: ... and the value is an object
    schema_ok:   the object passes ReviewAnalysis (fields, enum, lengths, distinct keywords)
    correct:     sentiment label (04c extract_label on the leniently parsed object) vs gt; None if no label
    """
    try:
        value = json.loads(content)
        json_syntax = True
    except json.JSONDecodeError:
        value, json_syntax = None, False
    _, _, obj = task04c.parse_output(content)
    try:
        schema_ok = obj is not None and ReviewAnalysis.model_validate(obj) is not None
    except ValidationError:
        schema_ok = False
    label = task04c.extract_label(obj) if obj is not None else None
    return {
        "correct": None if label is None else label == item["gt"],
        "json_syntax": json_syntax,
        "json_object": isinstance(value, dict),
        "schema_ok": schema_ok,
    }
