"""
Prompt library tests (no API calls):

1. parity:   a ported template renders exactly what the original Python prompt produced
2. snapshot: every template, rendered with fixed fixture inputs, matches tests/snapshots/
             (an intended prompt change shows up as a reviewable diff; refresh with --update)

Run: direnv exec . env PYTHONPATH=./src:./src/week02_prompt .venv/bin/python \
         src/week02_prompt/tests/05b_test_prompt_library.py [--update]
(direnv is needed only because importing framework.chat checks BEIJING_API_KEY.)
"""

import difflib
import importlib.util
import json
import sys
from pathlib import Path

from common.sessions import Session

from framework.prompts import list_templates, render_messages
from framework.rag import NOT_FOUND, PROMPTS

TASK_DIR = Path(__file__).resolve().parents[1]
SNAPSHOT_DIR = Path(__file__).resolve().parent / "snapshots"


def load_task(filename):
    spec = importlib.util.spec_from_file_location(
        filename.split("_")[0], TASK_DIR / filename
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


task04b = load_task("04b_reasoning_control.py")
task04c = load_task("04c_prompt_json_constraints.py")

SENTIMENT_EXAMPLES = [
    {"review": review, "answer_json": json.dumps(answer, ensure_ascii=False)}
    for review, answer in task04c.FEW_SHOT
]
CODE = "def divide_list(numbers, divisor):\n    return [n / divisor for n in numbers]"

FIXTURES = {
    "chat/summary_compaction": {
        "existing_summary": "(无)",
        "new_conversations": "User: 我叫小明\nAI: 你好小明",
        "max_chars": 300,
    },
    "classification/intent.v1": {
        "labels": ["退换货", "其他"],
        "text": "我想退货",
        "context": "订单已签收",
    },
    "classification/intent.v2": {
        "label_definitions": {"退换货": "要求退换", "其他": "其余"},
        "text": "我想退货",
        "examples": [{"text": "能开发票吗", "label": "其他"}],
    },
    "extraction/review_sentiment": {
        "review": "物流很快",
        "reason_max_chars": 30,
        "keywords_max": 3,
        "examples": SENTIMENT_EXAMPLES,
    },
    "rag/grounded_answer": {
        "context": "[1] 差旅制度 | 2025 年\n住宿标准 500 元",
        "question": "住宿标准多少?",
        "not_found": NOT_FOUND,
    },
    "review/code_reviewer": {"code": CODE, "max_sentences": 3},
    "routing/reasoning_risk": {"question": "9.11 和 9.9 哪个大?"},
}


def split(template):
    """'classification/intent.v2.j2' -> ('classification/intent', 2)."""
    stem = template.removesuffix(".j2")
    name, version = stem.rsplit(".v", 1)
    return name, int(version)


def fixture_for(name, version):
    return FIXTURES.get(f"{name}.v{version}", FIXTURES.get(name))


def parity_checks():
    context, question = "[1] 差旅制度\n住宿标准 500 元", "住宿标准多少?"
    review = '说明书写着"IP68", 结果进水了。'
    conversations = "User: 我叫小明\nAI: 你好小明"
    return {
        "rag strict": (
            render_messages(
                "rag/grounded_answer",
                1,
                context=context,
                question=question,
                not_found=NOT_FOUND,
            ),
            [
                {
                    "role": "user",
                    "content": PROMPTS["strict"].format(
                        context=context, question=question
                    ),
                }
            ],
        ),
        "04b router": (
            render_messages("routing/reasoning_risk", 1, question=question),
            [
                {
                    "role": "user",
                    "content": task04b.SLM_ROUTER_PROMPT.format(question=question),
                }
            ],
        ),
        "04c C4": (
            render_messages(
                "extraction/review_sentiment",
                1,
                review=review,
                examples=SENTIMENT_EXAMPLES,
                reason_max_chars=task04c.REASON_MAX_CHARS,
                keywords_max=task04c.KEYWORDS_MAX,
            ),
            task04c.build_c4(review),
        ),
        "03b compaction": (
            render_messages(
                "chat/summary_compaction",
                1,
                existing_summary="(无)",
                new_conversations=conversations,
                max_chars=300,
            ),
            [
                {"role": "system", "content": Session._COMPACTION_SYSTEM},
                {
                    "role": "user",
                    "content": Session._COMPACTION_PROMPT.format(
                        existing_summary="(无)", new_conversations=conversations
                    ),
                },
            ],
        ),
    }


def main(update):
    failures = []
    checks = parity_checks()
    for label, (rendered, original) in checks.items():
        if rendered != original:
            failures.append(f"parity {label}")
            for r, o in zip(rendered, original):
                diff = difflib.unified_diff(
                    o["content"].splitlines(),
                    r["content"].splitlines(),
                    "original",
                    "template",
                    lineterm="",
                )
                print("\n".join(diff))

    templates = list_templates()
    SNAPSHOT_DIR.mkdir(exist_ok=True)
    for template in templates:
        name, version = split(template)
        fixture = fixture_for(name, version)
        if fixture is None:
            failures.append(f"no fixture for {template}")
            continue
        rendered = json.dumps(
            render_messages(name, version, **fixture), ensure_ascii=False, indent=1
        )
        path = SNAPSHOT_DIR / (
            template.replace("/", "__").removesuffix(".j2") + ".json"
        )
        if update or not path.exists():
            path.write_text(rendered + "\n", encoding="utf-8")
            print(f"wrote {path.name}")
        elif path.read_text(encoding="utf-8").rstrip("\n") != rendered:
            failures.append(f"snapshot {template}")
            diff = difflib.unified_diff(
                path.read_text(encoding="utf-8").splitlines(),
                rendered.splitlines(),
                "snapshot",
                "rendered",
                lineterm="",
            )
            print("\n".join(diff))

    total = len(checks) + len(templates)
    for f in failures:
        print(f"FAIL {f}")
    print(
        f"{total - len(failures)}/{total} passed ({len(checks)} parity, {len(templates)} snapshot)"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(update="--update" in sys.argv))
