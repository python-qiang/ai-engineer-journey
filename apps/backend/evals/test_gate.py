"""The CI regression gate: grades the committed records (evals/results/), never calls a model.

After a prompt or tool change, run `python -m evals.run --version <v> --run` first (spends tokens);
this test checks that the stored records still pass the gate.
"""

import pytest

from . import run
from .graders import grade

SHIPPED = "v2"
MODEL = "scnet/SCNet-Max"
REPS = 3


def _evaluate(version):
    if not run.store_path(version, "full", MODEL).exists():
        pytest.skip(f"no records for {version}; run `python -m evals.run --run` first")
    return run.evaluate(version, "full", MODEL, "dev", REPS)


def test_regression_suite_passes_every_run():
    out = _evaluate(SHIPPED)
    assert not out["gate_failed"], f"regression questions failed: {out['gate_failed']}"


def test_not_worse_than_v1_on_dev():
    """The shipped version may not lose more than 5 points of dev pass@1 against v1 (61 questions resolve ~12)."""
    cur = _evaluate(SHIPPED)["summary"]["合计"]["pass1"]
    base = _evaluate("v1")["summary"]["合计"]["pass1"]
    assert cur >= base - 0.05, (cur, base)


def test_graders_still_catch_known_failures():
    """The grader is part of the system under test: a lazy answer (names, no lines) must stay wrong."""
    item = next(i for i in run.load_eval_set("dev") if i["id"] == "imp11")
    lazy = "受影响: " + "、".join(f"`{q.split('.', 2)[2]}`" for q in item["affected"])
    assert not grade(item, lazy, 2)["correct"]
