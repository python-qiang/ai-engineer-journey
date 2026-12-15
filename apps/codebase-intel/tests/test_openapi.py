"""The committed openapi.json is the frontend's contract: it must match what the code serves."""

import json

from codebase_intel import openapi


def test_committed_contract_is_current():
    committed = json.loads(openapi.OUT.read_text(encoding="utf-8"))
    served = json.loads(openapi.render())
    assert committed == served, (
        "run `python -m codebase_intel.openapi` and regenerate the frontend types"
    )
