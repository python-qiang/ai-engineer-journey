"""
Pure-Python tests for framework.prompts (no API calls).

Run: PYTHONPATH=./src .venv/bin/python src/week02_prompt/tests/05a_test_prompts.py
"""

import sys

from jinja2 import UndefinedError

from framework.prompts import render_messages

INTENT = "classification/intent"
LABELS = ["退换货", "其他"]
DEFS = {"退换货": "要求退换", "其他": "其余"}


def check(name, condition):
    return None if condition else name


def expect_error(fn):
    try:
        fn()
    except UndefinedError:
        return True
    return False


def main():
    v1 = render_messages(INTENT, 1, labels=LABELS, text="我想退货")
    v1_ctx = render_messages(
        INTENT, 1, labels=LABELS, text="我想退货", context="订单已签收"
    )
    v2 = render_messages(
        INTENT,
        2,
        label_definitions=DEFS,
        text="t",
        examples=[{"text": "a", "label": "其他"}],
    )
    v2_plain = render_messages(INTENT, 2, label_definitions=DEFS, text="t")
    literal = render_messages(INTENT, 1, labels=LABELS, text="{{ 7 * 7 }}")[-1][
        "content"
    ]

    results = [
        check("v1 roles", [m["role"] for m in v1] == ["system", "user"]),
        check("v1 labels joined", "退换货、其他" in v1[0]["content"]),
        check("v1 no context block", "<context>" not in v1[1]["content"]),
        check(
            "v1 context block",
            v1_ctx[1]["content"].startswith("<context>\n订单已签收\n</context>"),
        ),
        check("v1 text last", v1_ctx[1]["content"].endswith("客户消息：我想退货")),
        check(
            "no blank lines", all("\n\n" not in m["content"] for m in v1 + v1_ctx + v2)
        ),
        check(
            "v2 few-shot turns",
            [m["role"] for m in v2] == ["system", "user", "assistant", "user"],
        ),
        check(
            "v2 without examples", [m["role"] for m in v2_plain] == ["system", "user"]
        ),
        check("v2 definitions", "- 退换货: 要求退换" in v2[0]["content"]),
        check("user braces kept literally", literal == "客户消息：{{ 7 * 7 }}"),
        check(
            "missing text raises",
            expect_error(lambda: render_messages(INTENT, 1, labels=LABELS)),
        ),
        check(
            "missing labels raises",
            expect_error(lambda: render_messages(INTENT, 1, text="x")),
        ),
    ]
    failures = [name for name in results if name]
    for name in failures:
        print(f"FAIL {name}")
    print(f"{len(results) - len(failures)}/{len(results)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
