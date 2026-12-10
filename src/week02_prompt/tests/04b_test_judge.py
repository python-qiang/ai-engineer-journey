"""
Pure-Python tests for framework.judging.judge (no API calls).

Run: python src/week02_prompt/tests/04b_test_judge.py
Expected values use True / False / None (None = invalid, cannot judge).
"""

import sys

from framework.judging import judge

# (group, pred, gt, expected)
CASES = [
    # correct
    ("correct", "10", "10", True),
    ("correct", "0", "0", True),
    ("correct", "小明", "小明", True),
    ("correct", "1,2", "1,2", True),
    ("correct", "B", "B", True),
    ("correct", "False", "False", True),
    # wrong
    ("wrong", "3", "2", False),
    ("wrong", "184", "34", False),
    ("wrong", "三毛", "小明", False),
    ("wrong", "白色", "黑色", False),
    ("wrong", "C", "B", False),
    ("wrong", "1,3", "1,2", False),
    ("wrong", "2,1", "1,2", False),
    ("wrong", "True", "False", False),
    ("wrong", "Hydrogen", "H", False),
    ("wrong", "无", "1,2", False),
    ("wrong", "全关", "1,2", False),
    # invalid: nothing extractable, never guess
    ("invalid", "", "10", None),
    ("invalid", None, "10", None),
    ("invalid", "很难说", "10", None),
    ("invalid", "。", "小明", None),
    ("invalid", "不知道", "False", None),
    ("invalid", "开关1和2", "1,2", None),
    ("invalid", "1/0", "2/5", None),
    ("invalid", "经过一长串推理得出另一个结论而且没有给出任何相关答案", "黑色", None),
    # percent: 9% is treated as equivalent to 9
    ("percent", "9", "9%", True),
    ("percent", "9%", "9%", True),
    ("percent", "9.0", "9%", True),
    ("percent", "10%", "9%", False),
    # fraction: right value AND lowest terms (questions ask for "最简分数")
    ("fraction", "2/5", "2/5", True),
    ("fraction", "0.4", "2/5", False),
    ("fraction", "6/15", "2/5", False),
    ("fraction", "6/15 = 2/5", "2/5", True),
    ("fraction", "2/5 (即 0.4)", "2/5", True),
    ("fraction", "1/5", "2/5", False),
    ("fraction", "2 / 5", "2/5", True),
    # full-width characters
    ("fullwidth", "１０", "10", True),
    ("fullwidth", "９％", "9%", True),
    ("fullwidth", "Ｂ", "B", True),
    ("fullwidth", "１、２", "1,2", True),
    ("fullwidth", "２／５", "2/5", True),
    # explanation around exactly one candidate
    ("explained", "答案是10只", "10", True),
    ("explained", "还剩0只", "0", True),
    ("explained", "选B", "B", True),
    ("explained", "B（叶绿体）", "B", True),
    ("explained", "答案是False", "False", True),
    ("explained", "小明。", "小明", True),
    # several different candidates: refuse to guess
    ("multiple", "9只，但从常理说是0只", "0", None),
    ("multiple", "2 + 8 = 10", "10", None),
    ("multiple", "B或C", "B", None),
    ("multiple", "The answer is B", "B", None),
    ("multiple", "不是True也不是False", "False", None),
    ("multiple", "是小明", "小明", None),
    ("multiple", "经过推理，A 能确定自己戴的是黑色帽子", "黑色", None),
]


def main():
    failures = []
    for group, pred, gt, expected in CASES:
        actual = judge(pred, gt)
        if actual is not expected:
            failures.append((group, pred, gt, expected, actual))

    for group, pred, gt, expected, actual in failures:
        print(
            f"FAIL [{group}] judge({pred!r}, {gt!r}) expected {expected}, got {actual}"
        )
    print(f"{len(CASES) - len(failures)}/{len(CASES)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
