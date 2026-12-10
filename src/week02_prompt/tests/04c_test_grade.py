"""
Pure-Python tests for the 04c grading layers (no API calls).

Run: direnv exec . env PYTHONPATH=./src .venv/bin/python src/week02_prompt/tests/04c_test_grade.py
(direnv is needed only because importing framework.chat checks BEIJING_API_KEY.)
"""

import importlib.util
import sys
from pathlib import Path

_path = Path(__file__).resolve().parents[1] / "04c_prompt_json_constraints.py"
_spec = importlib.util.spec_from_file_location("task04c", _path)
task = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(task)

GOOD = '{"sentiment": "负面", "reason": "进水坏了", "keywords": ["防水"]}'

# (name, content, gt, expected subset of grade())
CASES = [
    (
        "strict ok",
        GOOD,
        "负面",
        {"strict_ok": True, "recovery": "strict", "schema_errors": [], "correct": True},
    ),
    ("strict wrong label", GOOD, "正面", {"strict_ok": True, "correct": False}),
    (
        "fenced",
        f"```json\n{GOOD}\n```",
        "负面",
        {"strict_ok": False, "recovery": "fence", "correct": True},
    ),
    ("fence no lang", f"```\n{GOOD}\n```", "负面", {"recovery": "fence"}),
    (
        "text around",
        f"分析如下:\n{GOOD}\n以上。",
        "负面",
        {"recovery": "extract", "schema_errors": []},
    ),
    (
        "unescaped quote",
        '{"sentiment": "负面", "reason": "写着"IP68"却进水", "keywords": ["防水"]}',
        "负面",
        {
            "recovery": None,
            "schema_errors": ["unparseable"],
            "label": None,
            "correct": None,
        },
    ),
    ("not json", "负面", "负面", {"recovery": None, "correct": None}),
    ("json list", '["负面"]', "负面", {"recovery": None, "correct": None}),
    (
        "c1 style keys",
        '{"情感": "正面", "理由": "好用"}',
        "正面",
        {"strict_ok": True, "label": "正面", "correct": True},
    ),
    (
        "bad enum",
        '{"sentiment": "积极", "reason": "好", "keywords": ["a"]}',
        "正面",
        {"schema_errors": ["bad sentiment '积极'"], "label": None, "correct": None},
    ),
    (
        "extra key",
        '{"sentiment": "中性", "reason": "陈述", "keywords": ["a"], "score": 3}',
        "中性",
        {"schema_errors": ["extra ['score']"], "correct": True},
    ),
    (
        "missing key",
        '{"sentiment": "中性", "reason": "陈述"}',
        "中性",
        {"schema_errors": ["missing ['keywords']"]},
    ),
    (
        "reason too long",
        '{"sentiment": "中性", "reason": "' + "长" * 31 + '", "keywords": ["a"]}',
        "中性",
        {"schema_errors": ["bad reason (len=31)"]},
    ),
    (
        "too many keywords",
        '{"sentiment": "中性", "reason": "r", "keywords": ["a", "b", "c", "d"]}',
        "中性",
        {"schema_errors": ["bad keywords"]},
    ),
    (
        "keywords not list",
        '{"sentiment": "中性", "reason": "r", "keywords": "a"}',
        "中性",
        {"schema_errors": ["bad keywords"]},
    ),
]


def main():
    failures = []
    for name, content, gt, expected in CASES:
        actual = task.grade(content, gt)
        diff = {k: (v, actual[k]) for k, v in expected.items() if actual[k] != v}
        if diff:
            failures.append((name, diff))
    for name, diff in failures:
        print(f"FAIL [{name}] expected vs actual: {diff}")
    print(f"{len(CASES) - len(failures)}/{len(CASES)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
