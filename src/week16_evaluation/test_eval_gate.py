"""
test_eval_gate.py - 16g 的"CI 回归门槛": 只读缓存, 不调用模型, 所以每次提交都可以跑

    cd src && PYTHONPATH=. ../.venv/bin/python -m pytest week16_evaluation/test_eval_gate.py -q

真实的 CI 里, 改了 prompt 或工具之后要先跑 eval.py 产生新记录(花 token), 这里检查的是"已有记录是否通过门槛"。
没有缓存时跳过, 不算失败。
"""

import pytest

from week16_evaluation import eval as ev
from week16_evaluation.graders import grade

CURRENT = "v2_prompt"  # the version 16g picked on dev (Part A)
MODEL = "scnet/SCNet-Max"
REPS = 3


def test_regression_suite_passes_every_run():
    if not ev.store_path(CURRENT, "full", MODEL).exists():
        pytest.skip(f"no cached runs for {CURRENT}; run eval.py first")
    out = ev.evaluate(CURRENT, "full", MODEL, "dev", REPS, cache_only=True)
    assert not out["gate_failed"], f"regression questions failed: {out['gate_failed']}"


def test_not_worse_than_baseline_on_dev():
    """The shipped version may not lose more than 5 points of dev pass@1 against v1 (16b: 61 questions resolve ~12)."""
    if not ev.store_path(CURRENT, "full", MODEL).exists():
        pytest.skip(f"no cached runs for {CURRENT}")
    cur = ev.evaluate(CURRENT, "full", MODEL, "dev", REPS, cache_only=True)["summary"][
        "合计"
    ]["pass1"]
    base = ev.evaluate("v1", "full", MODEL, "dev", REPS, cache_only=True)["summary"][
        "合计"
    ]["pass1"]
    assert cur >= base - 0.05, (cur, base)


def test_graders_still_catch_known_failures():
    """The grader is part of the system under test: a lazy answer (names, no lines) must stay wrong."""
    item = next(i for i in ev.load_eval_set("dev") if i["id"] == "imp11")
    lazy = "受影响: " + "、".join(f"`{q.split('.', 2)[2]}`" for q in item["affected"])
    assert not grade(item, lazy, 2)["correct"]
